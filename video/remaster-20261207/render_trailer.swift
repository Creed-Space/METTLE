import Foundation
import CoreGraphics
import CoreText
import ImageIO
import UniformTypeIdentifiers

// ============================================================================
// METTLE Explainer Film — Procedural 1080p CoreGraphics / CoreText Renderer
// 100% project-authored, deterministic, zero AI video or images.
// Word-synced to the 2:00 (120.0s) Gemini 3.8 narration & Lyria 3 Pro score.
// ============================================================================

let W: Int = 1920
let H: Int = 1080
let FPS: Double = 30.0
let TOTAL_DURATION: Double = 120.0
let TOTAL_FRAMES: Int = 3600 // 120.00s @ 30fps exact match to v3 audio

// MARK: - Math & Easing Helpers

@inline(__always) func clamp01(_ x: Double) -> Double {
    return x < 0 ? 0 : (x > 1 ? 1 : x)
}

@inline(__always) func lerp(_ a: Double, _ b: Double, _ t: Double) -> Double {
    return a + (b - a) * t
}

@inline(__always) func smoothstep(_ edge0: Double, _ edge1: Double, _ x: Double) -> Double {
    let t = clamp01((x - edge0) / max(1e-6, edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)
}

@inline(__always) func easeOutCubic(_ x: Double) -> Double {
    let t = clamp01(x)
    let inv = 1.0 - t
    return 1.0 - inv * inv * inv
}

@inline(__always) func easeInOutCubic(_ x: Double) -> Double {
    let t = clamp01(x)
    return t < 0.5 ? 4.0 * t * t * t : 1.0 - pow(-2.0 * t + 2.0, 3.0) / 2.0
}

@inline(__always) func ramp(_ t: Double, _ start: Double, _ dur: Double) -> Double {
    return easeOutCubic((t - start) / max(1e-4, dur))
}

@inline(__always) func sceneAlpha(_ t: Double, _ start: Double, _ end: Double, fadeIn: Double = 0.55, fadeOut: Double = 0.50) -> Double {
    // Clean dip-through-backdrop transition so adjacent chapter headlines never overlap
    let aIn = start <= 0.01 ? smoothstep(0.0, 0.75, t) : smoothstep(start + 0.08, start + 0.08 + fadeIn, t)
    let aOut = end >= TOTAL_DURATION - 0.3
        ? (1.0 - smoothstep(TOTAL_DURATION - 1.35, TOTAL_DURATION - 0.15, t))
        : (1.0 - smoothstep(end - fadeOut - 0.08, end - 0.08, t))
    return clamp01(aIn * aOut)
}

struct RGBA {
    let r: CGFloat
    let g: CGFloat
    let b: CGFloat
    let a: CGFloat

    init(_ r: Double, _ g: Double, _ b: Double, _ a: Double = 1.0) {
        self.r = CGFloat(r)
        self.g = CGFloat(g)
        self.b = CGFloat(b)
        self.a = CGFloat(a)
    }

    init(hex: UInt32, a: Double = 1.0) {
        self.r = CGFloat((hex >> 16) & 0xFF) / 255.0
        self.g = CGFloat((hex >> 8) & 0xFF) / 255.0
        self.b = CGFloat(hex & 0xFF) / 255.0
        self.a = CGFloat(a)
    }

    func withAlpha(_ alpha: Double) -> RGBA {
        RGBA(Double(r), Double(g), Double(b), alpha)
    }

    var cgColor: CGColor {
        CGColor(colorSpace: colorSpace, components: [r, g, b, a])!
    }
}

let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!

// Brand Palette — Unified with METTLE obsidian + Witnessed Flame teal + warm brass + glacier
let C_BG       = RGBA(hex: 0x07080F)
let C_PANEL    = RGBA(hex: 0x0F1320, a: 0.90)
let C_PANEL2   = RGBA(hex: 0x13192A, a: 0.94)
let C_INSET    = RGBA(hex: 0x0A0D18, a: 0.96)
let C_BORDER   = RGBA(hex: 0x2DD4BF, a: 0.22)
let C_BORDER_W = RGBA(hex: 0xE2E8F0, a: 0.13)
let C_TEXT     = RGBA(hex: 0xF1F5F9)
let C_MUTED    = RGBA(hex: 0x9CA3B8)
let C_SUBTLE   = RGBA(hex: 0x6F7891)
let C_TEAL     = RGBA(hex: 0x2DD4BF)
let C_TEAL_HI  = RGBA(hex: 0x5EEAD4)
let C_PRIMARY  = RGBA(hex: 0x14B8A6)
let C_GOLD     = RGBA(hex: 0xE6BE7A)
let C_SKY      = RGBA(hex: 0x7CC4FA)
let C_AMBER    = RGBA(hex: 0xF59E6C)
let C_ROSE     = RGBA(hex: 0xF87171)

// MARK: - Assets & Fonts

final class Assets {
    var displayBold: CGFont!
    var displayMed: CGFont!
    var bodyReg: CGFont!
    var bodyMed: CGFont!
    var bodySemi: CGFont!
    var monoReg: CGFont!
    var monoMed: CGFont!

    var markImg: CGImage?
    var spriteSharp: CGImage!
    var spriteMid: CGImage!
    var bgBasePtr: UnsafeMutableRawPointer!
    var glowTealImg: CGImage!
    var glowGoldImg: CGImage!
    var glowSkyImg: CGImage!

    init(assetsDir: String) {
        let fDir = assetsDir + "/fonts/"
        displayBold = loadFont(fDir + "SpaceGrotesk-Bold.ttf")
        displayMed  = loadFont(fDir + "SpaceGrotesk-Medium.ttf")
        bodyReg     = loadFont(fDir + "Inter-Regular.ttf")
        bodyMed     = loadFont(fDir + "Inter-Medium.ttf")
        bodySemi    = loadFont(fDir + "Inter-SemiBold.ttf")
        monoReg     = loadFont(fDir + "JetBrainsMono-Regular.ttf")
        monoMed     = loadFont(fDir + "JetBrainsMono-Medium.ttf")

        markImg = loadImage(assetsDir + "/mettle-mark-512.png")

        spriteSharp = makeBokehSprite(size: 28, r: 0.48, g: 0.92, b: 0.85, sharpness: 0.92)
        spriteMid   = makeBokehSprite(size: 40, r: 0.25, g: 0.76, b: 0.74, sharpness: 0.50)

        glowTealImg = makeGlowOrbImage(size: 128, color: RGBA(hex: 0x14B8A6, a: 1.0))
        glowGoldImg = makeGlowOrbImage(size: 128, color: RGBA(hex: 0xE6BE7A, a: 1.0))
        glowSkyImg  = makeGlowOrbImage(size: 128, color: RGBA(hex: 0x38BDF8, a: 1.0))
        bgBasePtr   = makeBgBaseBuffer()
    }

    deinit {
        bgBasePtr?.deallocate()
    }

    private func makeGlowOrbImage(size: Int, color: RGBA) -> CGImage {
        let c = CGContext(
            data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        )!
        let half = CGFloat(size) * 0.5
        let grad = CGGradient(colorsSpace: colorSpace, colors: [
            color.withAlpha(1.0).cgColor,
            color.withAlpha(0.34).cgColor,
            color.withAlpha(0.0).cgColor
        ] as CFArray, locations: [0.0, 0.42, 1.0])!
        c.drawRadialGradient(grad, startCenter: CGPoint(x: half, y: half), startRadius: 0,
                             endCenter: CGPoint(x: half, y: half), endRadius: half, options: [])
        return c.makeImage()!
    }

    private func makeBgBaseBuffer() -> UnsafeMutableRawPointer {
        let byteCount = W * H * 4
        let ptr = UnsafeMutableRawPointer.allocate(byteCount: byteCount, alignment: 64)
        let c = CGContext(
            data: ptr, width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        )!
        let bgGrad = CGGradient(colorsSpace: colorSpace, colors: [
            RGBA(hex: 0x06070D).cgColor,
            RGBA(hex: 0x0A0E19).cgColor,
            RGBA(hex: 0x070912).cgColor
        ] as CFArray, locations: [0.0, 0.55, 1.0])!
        c.drawLinearGradient(bgGrad, start: CGPoint(x: 0, y: CGFloat(H)), end: CGPoint(x: CGFloat(W), y: 0), options: [])
        let vig = CGGradient(colorsSpace: colorSpace, colors: [
            RGBA(0, 0, 0, 0.0).cgColor,
            RGBA(hex: 0x06070D, a: 0.42).cgColor
        ] as CFArray, locations: [0.62, 1.0])!
        c.drawRadialGradient(vig,
                             startCenter: CGPoint(x: Double(W) * 0.5, y: Double(H) * 0.5), startRadius: 360,
                             endCenter: CGPoint(x: Double(W) * 0.5, y: Double(H) * 0.5), endRadius: 1180, options: [.drawsAfterEndLocation])
        return ptr
    }

    private func loadFont(_ path: String) -> CGFont {
        guard let provider = CGDataProvider(filename: path),
              let font = CGFont(provider) else {
            fatalError("Failed to load font: \(path)")
        }
        return font
    }

    private func loadImage(_ path: String) -> CGImage? {
        let url = URL(fileURLWithPath: path)
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(src, 0, nil)
    }

    func ctFont(_ cgFont: CGFont, size: CGFloat) -> CTFont {
        CTFontCreateWithGraphicsFont(cgFont, size, nil, nil)
    }

    private func makeBokehSprite(size: Int, r: Double, g: Double, b: Double, sharpness: Double) -> CGImage {
        let ctx = CGContext(
            data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        )!
        let half = CGFloat(size) * 0.5
        let colors: [CGColor]
        let locs: [CGFloat]
        if sharpness > 0.7 {
            colors = [
                RGBA(0.95, 0.99, 1.0, 0.96).cgColor,
                RGBA(r, g, b, 0.80).cgColor,
                RGBA(r, g, b, 0.15).cgColor,
                RGBA(r, g, b, 0.0).cgColor
            ]
            locs = [0.0, 0.24, 0.56, 1.0]
        } else if sharpness > 0.35 {
            colors = [
                RGBA(r, g, b, 0.60).cgColor,
                RGBA(r, g, b, 0.24).cgColor,
                RGBA(r, g, b, 0.045).cgColor,
                RGBA(r, g, b, 0.0).cgColor
            ]
            locs = [0.0, 0.42, 0.78, 1.0]
        } else {
            colors = [
                RGBA(r, g, b, 0.30).cgColor,
                RGBA(r, g, b, 0.14).cgColor,
                RGBA(r, g, b, 0.03).cgColor,
                RGBA(r, g, b, 0.0).cgColor
            ]
            locs = [0.0, 0.56, 0.84, 1.0]
        }
        let grad = CGGradient(colorsSpace: colorSpace, colors: colors as CFArray, locations: locs)!
        ctx.drawRadialGradient(grad, startCenter: CGPoint(x: half, y: half), startRadius: 0,
                               endCenter: CGPoint(x: half, y: half), endRadius: half, options: [])
        return ctx.makeImage()!
    }
}

// MARK: - CoreGraphics Drawing Primitives (Top-Left Coordinate System)

func measureText(_ text: String, font: CTFont, tracking: Double = 0) -> Double {
    let attrs: [CFString: Any] = [
        kCTFontAttributeName: font,
        kCTKernAttributeName: NSNumber(value: tracking)
    ]
    let line = CTLineCreateWithAttributedString(CFAttributedStringCreate(nil, text as CFString, attrs as CFDictionary)!)
    return Double(CTLineGetBoundsWithOptions(line, []).width)
}

@discardableResult
func drawText(_ ctx: CGContext, _ text: String, x: Double, y: Double, font: CTFont, color: RGBA,
              tracking: Double = 0, align: Int = 0) -> Double {
    let attrs: [CFString: Any] = [
        kCTFontAttributeName: font,
        kCTForegroundColorAttributeName: color.cgColor,
        kCTKernAttributeName: NSNumber(value: tracking)
    ]
    let astr = CFAttributedStringCreate(nil, text as CFString, attrs as CFDictionary)!
    let line = CTLineCreateWithAttributedString(astr)
    let w = Double(CTLineGetBoundsWithOptions(line, []).width)
    var drawX = x
    if align == 1 { drawX -= w * 0.5 }
    else if align == 2 { drawX -= w }
    let ascent = Double(CTFontGetAscent(font))

    ctx.saveGState()
    ctx.translateBy(x: CGFloat(drawX), y: CGFloat(y + ascent))
    ctx.scaleBy(x: 1, y: -1)
    ctx.textMatrix = .identity
    ctx.textPosition = .zero
    CTLineDraw(line, ctx)
    ctx.restoreGState()
    return w
}

@discardableResult
func drawWrappedText(_ ctx: CGContext, _ text: String, x: Double, y: Double, width: Double,
                     font: CTFont, color: RGBA, lineHeight: Double, tracking: Double = 0) -> Int {
    let words = text.split(separator: " ").map(String.init)
    var lines: [String] = []
    var current = ""
    for w in words {
        let candidate = current.isEmpty ? w : current + " " + w
        if measureText(candidate, font: font, tracking: tracking) > width && !current.isEmpty {
            lines.append(current)
            current = w
        } else {
            current = candidate
        }
    }
    if !current.isEmpty { lines.append(current) }
    for (i, ln) in lines.enumerated() {
        drawText(ctx, ln, x: x, y: y + Double(i) * lineHeight, font: font, color: color, tracking: tracking)
    }
    return lines.count
}

func drawImageTopLeft(_ ctx: CGContext, _ img: CGImage, rect: CGRect, alpha: Double = 1.0) {
    ctx.saveGState()
    ctx.setAlpha(CGFloat(clamp01(alpha)))
    ctx.translateBy(x: rect.minX, y: rect.maxY)
    ctx.scaleBy(x: 1, y: -1)
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: rect.width, height: rect.height))
    ctx.restoreGState()
}

func roundedRectPath(_ rect: CGRect, radius: CGFloat) -> CGPath {
    CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil)
}

func fillRoundedRect(_ ctx: CGContext, _ rect: CGRect, radius: Double, fill: RGBA,
                     stroke: RGBA? = nil, lineWidth: Double = 1.0) {
    let path = roundedRectPath(rect, radius: CGFloat(radius))
    ctx.saveGState()
    ctx.addPath(path)
    ctx.setFillColor(fill.cgColor)
    ctx.fillPath()
    if let st = stroke {
        ctx.addPath(path)
        ctx.setStrokeColor(st.cgColor)
        ctx.setLineWidth(CGFloat(lineWidth))
        ctx.strokePath()
    }
    ctx.restoreGState()
}

func drawGlassCard(_ ctx: CGContext, rect: CGRect, radius: Double = 20, alpha: Double = 1.0,
                   accentBorder: RGBA = C_BORDER, tintTop: RGBA? = nil) {
    ctx.saveGState()
    ctx.setAlpha(CGFloat(clamp01(alpha)))
    let path = roundedRectPath(rect, radius: CGFloat(radius))

    // Subtle layered obsidian elevation rim (zero CPU Gaussian blur overhead)
    ctx.saveGState()
    let rimPath = roundedRectPath(rect.offsetBy(dx: 0, dy: 6).insetBy(dx: -2, dy: -2), radius: CGFloat(radius + 2))
    ctx.addPath(rimPath)
    ctx.setFillColor(RGBA(0, 0, 0, 0.34).cgColor)
    ctx.fillPath()
    ctx.restoreGState()

    ctx.saveGState()
    ctx.addPath(path)
    ctx.clip()
    let topC = tintTop ?? RGBA(0.095, 0.135, 0.20, 0.92)
    let botC = RGBA(0.045, 0.055, 0.095, 0.96)
    let grad = CGGradient(colorsSpace: colorSpace, colors: [topC.cgColor, botC.cgColor] as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(grad, start: CGPoint(x: rect.minX, y: rect.minY),
                           end: CGPoint(x: rect.maxX, y: rect.maxY), options: [])

    let sheen = CGGradient(colorsSpace: colorSpace, colors: [
        accentBorder.withAlpha(0.0).cgColor,
        accentBorder.withAlpha(0.58).cgColor,
        accentBorder.withAlpha(0.0).cgColor
    ] as CFArray, locations: [0.0, 0.5, 1.0])!
    ctx.saveGState()
    ctx.clip(to: CGRect(x: rect.minX, y: rect.minY, width: rect.width, height: 2.0))
    ctx.drawLinearGradient(sheen, start: CGPoint(x: rect.minX, y: rect.minY),
                           end: CGPoint(x: rect.maxX, y: rect.minY), options: [])
    ctx.restoreGState()
    ctx.restoreGState()

    ctx.addPath(path)
    ctx.setStrokeColor(accentBorder.cgColor)
    ctx.setLineWidth(1.25)
    ctx.strokePath()
    ctx.restoreGState()
}

func drawGlowOrb(_ ctx: CGContext, cx: Double, cy: Double, radius: Double, color: RGBA) {
    let grad = CGGradient(colorsSpace: colorSpace, colors: [
        color.cgColor,
        color.withAlpha(Double(color.a) * 0.34).cgColor,
        color.withAlpha(0.0).cgColor
    ] as CFArray, locations: [0.0, 0.42, 1.0])!
    ctx.drawRadialGradient(grad,
                           startCenter: CGPoint(x: cx, y: cy), startRadius: 0,
                           endCenter: CGPoint(x: cx, y: cy), endRadius: CGFloat(radius), options: [])
}

@discardableResult
func drawPill(_ ctx: CGContext, text: String, x: Double, y: Double, font: CTFont,
              color: RGBA, bg: RGBA, border: RGBA, padX: Double = 16, padY: Double = 8, alpha: Double = 1.0) -> Double {
    let tw = measureText(text, font: font)
    let th = Double(CTFontGetAscent(font) + CTFontGetDescent(font))
    let rect = CGRect(x: x, y: y, width: tw + padX * 2, height: th + padY * 2)
    ctx.saveGState()
    ctx.setAlpha(CGFloat(clamp01(alpha)))
    fillRoundedRect(ctx, rect, radius: Double(rect.height) * 0.5, fill: bg, stroke: border, lineWidth: 1.2)
    drawText(ctx, text, x: x + padX, y: y + padY - 1, font: font, color: color)
    ctx.restoreGState()
    return Double(rect.width)
}

func drawAccentRule(_ ctx: CGContext, x: Double, y: Double, width: Double, progress: Double,
                    c1: RGBA = C_TEAL, c2: RGBA = C_GOLD) {
    let w = width * clamp01(progress)
    if w <= 1 { return }
    let grad = CGGradient(colorsSpace: colorSpace, colors: [c1.cgColor, c2.cgColor] as CFArray, locations: [0, 1])!
    ctx.saveGState()
    ctx.clip(to: CGRect(x: x, y: y, width: w, height: 2.5))
    ctx.drawLinearGradient(grad, start: CGPoint(x: x, y: y), end: CGPoint(x: x + width, y: y), options: [])
    ctx.restoreGState()
}

func drawSceneHeader(_ ctx: CGContext, assets: Assets, line1: String, line2: String? = nil,
                     line2Accent: Bool = true, x: Double = 110, y: Double = 104, size: CGFloat = 62,
                     enter: Double = 1.0) {
    let dy = (1.0 - enter) * 24.0
    let fH2  = assets.ctFont(assets.displayBold, size: size)

    drawText(ctx, line1, x: x, y: y + 10 + dy, font: fH2, color: C_TEXT, tracking: -1.6)
    if let l2 = line2 {
        drawText(ctx, l2, x: x, y: y + 10 + Double(size) * 1.12 + dy, font: fH2,
                 color: line2Accent ? C_TEAL : C_TEXT, tracking: -1.6)
    }
}

func drawFooterNote(_ ctx: CGContext, assets: Assets, text: String, accent: RGBA = C_MUTED, enter: Double = 1.0) {
    if enter <= 0.01 { return }
    let fNote = assets.ctFont(assets.bodyMed, size: 22)
    ctx.saveGState()
    ctx.setAlpha(CGFloat(enter))
    drawText(ctx, text, x: 110, y: 922 + (1.0 - enter) * 12.0, font: fNote, color: accent)
    ctx.restoreGState()
}

// MARK: - Continuous 3D Silk-Ribbon Particle Wave Backdrop

final class SilkWaveBackdrop {
    let cols = 60
    let rows = 32
    var sx: [Double]
    var sy: [Double]
    var sz: [Double]
    var sr: [Double]
    var sa: [Double]
    var scoc: [Double]

    init() {
        let count = cols * rows
        sx = [Double](repeating: 0, count: count)
        sy = [Double](repeating: 0, count: count)
        sz = [Double](repeating: 0, count: count)
        sr = [Double](repeating: 0, count: count)
        sa = [Double](repeating: 0, count: count)
        scoc = [Double](repeating: 0, count: count)
    }

    func draw(_ ctx: CGContext, t: Double, assets: Assets) {
        if let dst = ctx.data {
            memcpy(dst, assets.bgBasePtr, W * H * 4)
        }

        // Bookend prominence on opening (0..33s) and close (335..371s); serene depth in middle chapters
        let isBookend = clamp01((1.0 - smoothstep(26.0, 34.0, t)) + smoothstep(334.0, 342.0, t))
        let isMidDark = 1.0 - isBookend

        let originX = Double(W) * (0.51 + sin(t * 0.025) * 0.018)
        let originY = Double(H) * lerp(0.71, 0.80, isMidDark)
        let fov = 1520.0
        let focalDepth = 5.4 + sin(t * 0.04) * 0.22
        let pitch = lerp(0.24, 0.28, isMidDark)
        let cosP = cos(pitch), sinP = sin(pitch)
        let roll = lerp(-0.18, -0.09, isMidDark) + sin(t * 0.03) * 0.018
        let cosR = cos(roll), sinR = sin(roll)
        let camY = 1.65
        let camZ = -1.15
        let phase = t * 0.11
        let intensity = lerp(0.95, 0.46, isMidDark)

        // Pre-rendered radial glow sprites (zero per-frame radial gradient math)
        let brassMood = smoothstep(144.0, 152.0, t) * (1.0 - smoothstep(254.0, 262.0, t))
        let glowX = Double(W) * (0.68 - sin(t * 0.028) * 0.05)
        let glowY = Double(H) * lerp(0.58, 0.72, isMidDark)
        let r1 = 840.0
        drawImageTopLeft(ctx, assets.glowTealImg,
                         rect: CGRect(x: glowX - r1, y: glowY - r1, width: r1 * 2, height: r1 * 2),
                         alpha: (0.09 - 0.028 * brassMood) * intensity)
        let r2 = 620.0
        let gx2 = Double(W) * 0.26
        let gy2 = Double(H) * 0.80
        drawImageTopLeft(ctx, brassMood > 0.02 ? assets.glowGoldImg : assets.glowSkyImg,
                         rect: CGRect(x: gx2 - r2, y: gy2 - r2, width: r2 * 2, height: r2 * 2),
                         alpha: brassMood > 0.02 ? (0.05 * brassMood + 0.018) : (0.038 * intensity))

        for row in 0..<rows {
            let vNorm = Double(row) / Double(rows - 1)
            let zWorld = 2.65 + pow(vNorm, 1.32) * 11.2
            let rowOff = row * cols

            for col in 0..<cols {
                let uNorm = Double(col) / Double(cols - 1)
                let xWorld = (uNorm - 0.5) * 16.8

                let crestCenter = 0.35 + (uNorm - 0.5) * 0.16 + sin(uNorm * 3.1 - phase * 0.65) * 0.045
                let d1 = (vNorm - crestCenter) * 3.15
                let primaryFold = exp(-(d1 * d1)) * 1.18
                let d2 = (vNorm - 0.76 + (uNorm - 0.44) * 0.16) * 3.5
                let rearFold = exp(-(d2 * d2)) * 0.62
                let d3 = (vNorm - 0.14 - (uNorm - 0.5) * 0.12) * 4.1
                let valleyDip = -exp(-(d3 * d3)) * 0.32
                let undulation =
                    sin(uNorm * 5.2 - vNorm * 3.4 - phase) * 0.24 +
                    cos(uNorm * 3.1 + vNorm * 4.1 - phase * 0.72) * 0.18 +
                    sin(uNorm * 9.4 - vNorm * 6.5 + phase * 1.05) * 0.04
                let diagTilt = (uNorm - 0.5) * 0.86
                let yWorld = primaryFold + rearFold + valleyDip + undulation + diagTilt - 0.74

                let dy = yWorld - camY
                let dz = zWorld - camZ
                let yP = dy * cosP + dz * sinP
                let zP = -dy * sinP + dz * cosP

                let idx = rowOff + col
                if zP <= 0.75 {
                    sz[idx] = -1
                    sa[idx] = 0
                    continue
                }

                let xR = xWorld * cosR - yP * sinR
                let yR = xWorld * sinR + yP * cosR
                let scale = fov / zP
                let px = originX + xR * scale
                let py = originY - yR * scale

                // Smooth 4-edge screen fade mask prevents any particle or wireframe popping near frame borders
                let screenMask =
                    smoothstep(48.0, 220.0, px) *
                    smoothstep(48.0, 220.0, Double(W) - px) *
                    smoothstep(36.0, 180.0, py) *
                    smoothstep(36.0, 190.0, Double(H) - py)

                let coc = min(1.0, abs(zP - focalDepth) / 5.2)
                let ridgeLift = clamp01((yWorld + 0.65) / 1.9)
                let farFade = max(0.0, 1.0 - pow(vNorm, 1.85))
                let nearFade = smoothstep(0.0, 0.20, vNorm)
                let edgeFade = smoothstep(0.0, 0.16, uNorm) * smoothstep(0.0, 0.16, 1.0 - uNorm)

                let focusBoost = 1.0 - coc * 0.45
                let alpha = (0.12 + ridgeLift * 0.48) * focusBoost * farFade * nearFade * edgeFade * screenMask * intensity
                let baseRadius = (0.88 + ridgeLift * 0.56) * (scale / 235.0)
                let radius = baseRadius * (1.0 + coc * 1.75)

                sx[idx] = px
                sy[idx] = py
                sz[idx] = zP
                sr[idx] = max(0.75, min(7.5, radius))
                sa[idx] = clamp01(alpha)
                scoc[idx] = coc
            }
        }

        // Single-pass 3-bucket edge-faded focal wireframe paths
        let p0 = CGMutablePath()
        let p1 = CGMutablePath()
        let p2 = CGMutablePath()
        for row in 0..<rows {
            let rowOff = row * cols
            for col in 0..<cols {
                let i = rowOff + col
                if sz[i] < 0 || sa[i] < 0.035 { continue }
                let focusA = 1.0 - smoothstep(0.18, 0.48, scoc[i])
                if focusA <= 0.05 { continue }
                let pt0 = CGPoint(x: sx[i], y: sy[i])

                if col + 1 < cols && sz[i + 1] > 0 && sa[i + 1] >= 0.035 {
                    let segA = min(sa[i], sa[i + 1]) * focusA * 0.28
                    if segA >= 0.016 {
                        let target = segA < 0.055 ? p0 : (segA < 0.115 ? p1 : p2)
                        target.move(to: pt0)
                        target.addLine(to: CGPoint(x: sx[i + 1], y: sy[i + 1]))
                    }
                }
                if row + 1 < rows && sz[i + cols] > 0 && sa[i + cols] >= 0.035 {
                    let segA = min(sa[i], sa[i + cols]) * focusA * 0.28
                    if segA >= 0.016 {
                        let target = segA < 0.055 ? p0 : (segA < 0.115 ? p1 : p2)
                        target.move(to: pt0)
                        target.addLine(to: CGPoint(x: sx[i + cols], y: sy[i + cols]))
                    }
                }
            }
        }
        ctx.saveGState()
        ctx.setLineWidth(0.75)
        for (path, alpha) in [(p0, 0.036), (p1, 0.082), (p2, 0.145)] {
            ctx.setStrokeColor(RGBA(0.35, 0.80, 0.78, alpha).cgColor)
            ctx.addPath(path)
            ctx.strokePath()
        }
        ctx.restoreGState()

        // Luminous silk particles back-to-front (smoothly faded to zero before frame borders)
        ctx.saveGState()
        for row in stride(from: rows - 1, through: 0, by: -1) {
            let rowOff = row * cols
            for col in 0..<cols {
                let i = rowOff + col
                let alpha = sa[i]
                if sz[i] < 0 || alpha < 0.014 { continue }
                let x = sx[i], y = sy[i], r = sr[i]
                let coc = scoc[i]
                let sp = coc < 0.34 ? assets.spriteSharp! : assets.spriteMid!
                let dr = coc < 0.34 ? r * 2.2 : r * 2.0
                ctx.setAlpha(CGFloat(alpha))
                ctx.draw(sp, in: CGRect(x: x - dr, y: y - dr, width: dr * 2, height: dr * 2))
            }
        }
        ctx.restoreGState()

        // Upper readability veil (fast vertical linear gradient over top 420px only)
        let topVeil = CGGradient(colorsSpace: colorSpace, colors: [
            RGBA(hex: 0x06070E, a: 0.78).cgColor,
            RGBA(hex: 0x06070E, a: 0.24).cgColor,
            RGBA(hex: 0x06070E, a: 0.0).cgColor
        ] as CFArray, locations: [0.0, 0.52, 1.0])!
        ctx.drawLinearGradient(topVeil, start: CGPoint(x: 0, y: 0), end: CGPoint(x: 0, y: 420), options: [])
    }
}

// MARK: - Precision 3D Witnessed Flame Orbital Astrolabe

func drawMettleAstrolabe(_ ctx: CGContext, cx: Double, cy: Double, radius: Double, t: Double,
                         assets: Assets, alpha: Double, ringBoosts: (Double, Double, Double) = (1, 1, 1)) {
    ctx.saveGState()
    ctx.setAlpha(CGFloat(clamp01(alpha)))

    drawGlowOrb(ctx, cx: cx, cy: cy, radius: radius * 1.45, color: RGBA(hex: 0x14B8A6, a: 0.22))
    drawGlowOrb(ctx, cx: cx + 45, cy: cy - 35, radius: radius * 0.85, color: RGBA(hex: 0xE6BE7A, a: 0.09))

    // Calibrated outer precision bezel
    ctx.setStrokeColor(RGBA(hex: 0x94A3B8, a: 0.16).cgColor)
    ctx.setLineWidth(1.0)
    ctx.strokeEllipse(in: CGRect(x: cx - radius * 1.06, y: cy - radius * 1.06, width: radius * 2.12, height: radius * 2.12))

    for k in 0..<72 {
        let ang = Double(k) * (2.0 * .pi / 72.0) + t * 0.018
        let isMajor = (k % 6 == 0)
        let r0 = radius * (isMajor ? 1.02 : 1.045)
        let r1 = radius * 1.075
        ctx.setStrokeColor(RGBA(hex: isMajor ? 0x2DD4BF : 0x94A3B8, a: isMajor ? 0.44 : 0.18).cgColor)
        ctx.setLineWidth(isMajor ? 1.4 : 0.8)
        ctx.beginPath()
        ctx.move(to: CGPoint(x: cx + cos(ang) * r0, y: cy + sin(ang) * r0))
        ctx.addLine(to: CGPoint(x: cx + cos(ang) * r1, y: cy + sin(ang) * r1))
        ctx.strokePath()
    }

    func drawOrbit3D(rx: Double, tiltX: Double, tiltY: Double, rotZ: Double, phase: Double,
                     color: RGBA, boost: Double, width: Double, dashed: Bool = false) {
        let segs = 96
        let cX = cos(tiltX), sX = sin(tiltX)
        let cY = cos(tiltY), sY = sin(tiltY)
        let cZ = cos(rotZ), sZ = sin(rotZ)

        func proj(_ a: Double) -> (Double, Double, Double) {
            let x0 = cos(a) * rx
            let y0 = sin(a) * rx
            let y1 = y0 * cX
            let z1 = y0 * sX
            let x2 = x0 * cY + z1 * sY
            let z2 = -x0 * sY + z1 * cY
            let x3 = x2 * cZ - y1 * sZ
            let y3 = x2 * sZ + y1 * cZ
            let persp = 900.0 / (900.0 + z2)
            return (cx + x3 * persp, cy + y3 * persp, z2)
        }

        ctx.saveGState()
        if dashed {
            ctx.setLineDash(phase: CGFloat(t * 14), lengths: [6, 8])
        }
        for s in 0..<segs {
            let a0 = Double(s) / Double(segs) * 2.0 * .pi
            let a1 = Double(s + 1) / Double(segs) * 2.0 * .pi
            let p0 = proj(a0)
            let p1 = proj(a1)
            let depthFactor = clamp01(0.55 - p0.2 / (rx * 2.2))
            let segAlpha = (0.14 + depthFactor * 0.58) * boost
            ctx.setStrokeColor(color.withAlpha(segAlpha).cgColor)
            ctx.setLineWidth(CGFloat(width * (0.7 + depthFactor * 0.55)))
            ctx.beginPath()
            ctx.move(to: CGPoint(x: p0.0, y: p0.1))
            ctx.addLine(to: CGPoint(x: p1.0, y: p1.1))
            ctx.strokePath()
        }
        ctx.restoreGState()

        let trailSteps = 18
        for k in 0..<trailSteps {
            let frac = Double(k) / Double(trailSteps)
            let a0 = phase - frac * 0.65
            let a1 = phase - (frac + 1.0 / Double(trailSteps)) * 0.65
            let p0 = proj(a0)
            let p1 = proj(a1)
            let ta = (1.0 - frac) * 0.85 * boost
            ctx.setStrokeColor(color.withAlpha(ta).cgColor)
            ctx.setLineWidth(CGFloat((width + 1.5) * (1.0 - frac * 0.6)))
            ctx.beginPath()
            ctx.move(to: CGPoint(x: p0.0, y: p0.1))
            ctx.addLine(to: CGPoint(x: p1.0, y: p1.1))
            ctx.strokePath()
        }
        let bead = proj(phase)
        drawGlowOrb(ctx, cx: bead.0, cy: bead.1, radius: 18 * boost, color: color.withAlpha(0.75 * boost))
        ctx.setFillColor(RGBA(0.97, 0.99, 1.0, 0.95).cgColor)
        ctx.fillEllipse(in: CGRect(x: bead.0 - 3.5, y: bead.1 - 3.5, width: 7, height: 7))
    }

    drawOrbit3D(rx: radius * 0.92, tiltX: 1.06 + sin(t * 0.16) * 0.08, tiltY: 0.34 + cos(t * 0.13) * 0.11,
                rotZ: -0.35 + t * 0.036, phase: t * 0.52 + 0.4, color: C_TEAL, boost: ringBoosts.0, width: 2.0)
    drawOrbit3D(rx: radius * 0.78, tiltX: 1.18 - cos(t * 0.14) * 0.08, tiltY: -0.46 + sin(t * 0.15) * 0.10,
                rotZ: 0.52 - t * 0.032, phase: -t * 0.42 + 2.2, color: C_GOLD, boost: ringBoosts.1, width: 1.8)
    drawOrbit3D(rx: radius * 0.63, tiltX: 0.92 + sin(t * 0.20) * 0.09, tiltY: 0.52 - cos(t * 0.16) * 0.08,
                rotZ: 1.18 + t * 0.045, phase: t * 0.64 + 4.1, color: C_SKY, boost: ringBoosts.2, width: 1.6, dashed: true)

    // Precision inner obsidian medallion holding the Witnessed Flame mark
    let medR = radius * 0.34
    let medRect = CGRect(x: cx - medR, y: cy - medR, width: medR * 2, height: medR * 2)
    ctx.setFillColor(RGBA(hex: 0x0A121D, a: 0.95).cgColor)
    ctx.fillEllipse(in: medRect)
    ctx.setStrokeColor(C_TEAL.withAlpha(0.55).cgColor)
    ctx.setLineWidth(1.6)
    ctx.strokeEllipse(in: medRect)

    let innerRing = medRect.insetBy(dx: 8, dy: 8)
    ctx.setStrokeColor(C_TEAL.withAlpha(0.20).cgColor)
    ctx.setLineWidth(1.0)
    ctx.strokeEllipse(in: innerRing)

    if let mark = assets.markImg {
        let mSize = medR * 1.28
        drawImageTopLeft(ctx, mark, rect: CGRect(x: cx - mSize * 0.5, y: cy - mSize * 0.5, width: mSize, height: mSize), alpha: 0.98)
    }

    ctx.restoreGState()
}

// MARK: - Persistent Editorial Chrome

struct ChapterInfo {
    let id: String
    let label: String
    let start: Double
    let end: Double
}

let CHAPTERS: [ChapterInfo] = [
    ChapterInfo(id: "01-reverse",     label: "The reverse question",   start: 0.00,  end: 20.40),
    ChapterInfo(id: "02-challenges",  label: "Challenges and suites",  start: 20.40, end: 48.10),
    ChapterInfo(id: "03-credentials", label: "Signed credentials",     start: 48.10, end: 71.20),
    ChapterInfo(id: "04-boundaries",  label: "Honest boundaries",      start: 71.20, end: 99.10),
    ChapterInfo(id: "05-explore",     label: "Explore METTLE",         start: 99.10, end: TOTAL_DURATION),
]

func drawGlobalChrome(_ ctx: CGContext, t: Double, assets: Assets) {
    let chromeAlpha = smoothstep(0.3, 1.3, t) * (1.0 - smoothstep(TOTAL_DURATION - 1.35, TOTAL_DURATION - 0.15, t))
    if chromeAlpha <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(chromeAlpha))

    if let mark = assets.markImg {
        drawImageTopLeft(ctx, mark, rect: CGRect(x: 78, y: 44, width: 38, height: 38), alpha: 0.94)
    }
    let fBrand = assets.ctFont(assets.displayMed, size: 19)
    let fSub   = assets.ctFont(assets.bodyMed, size: 15)
    drawText(ctx, "METTLE", x: 128, y: 52, font: fBrand, color: C_TEXT.withAlpha(0.94), tracking: 2.0)
    drawText(ctx, "Inverse Turing protocol", x: 226, y: 54, font: assets.ctFont(assets.bodyReg, size: 15), color: C_MUTED.withAlpha(0.76))

    if let ch = CHAPTERS.first(where: { t >= $0.start && t < $0.end }) ?? CHAPTERS.last {
        drawText(ctx, ch.label, x: Double(W) - 80, y: 54, font: fSub, color: C_TEAL.withAlpha(0.84), align: 2)
    }

    // Razor-thin bottom timeline progress bar
    let railY = Double(H) - 18.0
    let railX = 80.0
    let railW = Double(W) - 160.0
    ctx.setFillColor(RGBA(hex: 0x94A3B8, a: 0.12).cgColor)
    ctx.fill(CGRect(x: railX, y: railY, width: railW, height: 2.0))

    let prog = clamp01(t / TOTAL_DURATION)
    ctx.setFillColor(C_TEAL.withAlpha(0.68).cgColor)
    ctx.fill(CGRect(x: railX, y: railY, width: railW * prog, height: 2.0))

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 01: The Reverse Question (0.00s -> 20.40s)
// ============================================================================

func drawScene01ReverseQuestion(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 0.0, 20.40, fadeIn: 0.70, fadeOut: 0.50)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    // Phase 1 (0.4s..4.3s): Familiar human checkbox fades cleanly out as METTLE enters
    let checkboxIn = ramp(t, 0.4, 0.7)
    let checkboxOut = 1.0 - smoothstep(3.8, 4.55, t)
    let cbAlpha = checkboxIn * checkboxOut
    if cbAlpha > 0.01 {
        let cbRect = CGRect(x: 110, y: 390 + (1.0 - checkboxIn) * 20.0, width: 520, height: 124)
        drawGlassCard(ctx, rect: cbRect, radius: 18, alpha: cbAlpha * 0.92, accentBorder: C_BORDER_W)
        ctx.saveGState()
        ctx.setAlpha(CGFloat(cbAlpha))
        let sq = CGRect(x: 146, y: cbRect.minY + 38, width: 48, height: 48)
        fillRoundedRect(ctx, sq, radius: 8, fill: C_INSET, stroke: C_MUTED.withAlpha(0.65), lineWidth: 2.0)
        let checkP = ramp(t, 1.8, 0.45)
        if checkP > 0.01 {
            ctx.setStrokeColor(C_MUTED.withAlpha(checkP).cgColor)
            ctx.setLineWidth(3.5)
            ctx.setLineCap(.round)
            ctx.setLineJoin(.round)
            ctx.beginPath()
            ctx.move(to: CGPoint(x: sq.minX + 12, y: sq.minY + 25))
            ctx.addLine(to: CGPoint(x: sq.minX + 21, y: sq.minY + 34))
            ctx.addLine(to: CGPoint(x: sq.minX + 37, y: sq.minY + 15))
            ctx.strokePath()
        }
        drawText(ctx, "I am human", x: 218, y: cbRect.minY + 36, font: assets.ctFont(assets.displayMed, size: 30), color: C_TEXT.withAlpha(0.82))
        drawText(ctx, "Conventional CAPTCHA", x: 218, y: cbRect.minY + 76, font: assets.ctFont(assets.bodyReg, size: 16), color: C_SUBTLE)
        ctx.restoreGState()
    }

    // Astrolabe rises as METTLE enters (4.4s)
    let astroIn = ramp(t, 4.3, 1.4)
    let b1 = 0.78 + 0.48 * ramp(t, 11.2, 0.8)
    let b2 = 0.72 + 0.50 * ramp(t, 14.0, 0.8)
    let b3 = 0.72 + 0.50 * ramp(t, 16.8, 0.8)
    drawMettleAstrolabe(ctx, cx: 1390, cy: 520, radius: 285 * (0.88 + 0.12 * astroIn),
                        t: t, assets: assets, alpha: max(0.30 * ramp(t, 0.3, 1.2), astroIn), ringBoosts: (b1, b2, b3))

    // Main METTLE Hero Title Stack (enters cleanly at 4.55s when "METTLE" is spoken)
    let heroIn = ramp(t, 4.55, 0.9)
    if heroIn > 0.01 {
        let dy = (1.0 - heroIn) * 28.0
        let fH1   = assets.ctFont(assets.displayBold, size: 92)
        let fLead = assets.ctFont(assets.bodyReg, size: 26)
        let fPill = assets.ctFont(assets.bodyMed, size: 17)

        drawText(ctx, "Measure your", x: 110, y: 224 + dy, font: fH1, color: C_TEXT.withAlpha(heroIn), tracking: -2.6)
        drawText(ctx, "mettle.", x: 110, y: 322 + dy, font: fH1, color: C_TEAL.withAlpha(heroIn), tracking: -2.6)

        drawAccentRule(ctx, x: 110, y: 448, width: 120, progress: ramp(t, 5.2, 0.8))

        let leadIn = ramp(t, 5.5, 0.9)
        if leadIn > 0.01 {
            drawWrappedText(ctx, "Machine Evaluation Through Turing-inverse Logic Examination: tasks built for machine capabilities, scored in a bounded session.",
                            x: 110, y: 480 + (1.0 - leadIn) * 16.0, width: 780,
                            font: fLead, color: C_MUTED.withAlpha(leadIn), lineHeight: 38)
        }

        // Three kinetic pillars synced to spoken policy / tasks / session record
        let pillars: [(Double, String, RGBA)] = [
            (11.4, "Named versioned policy", C_TEAL),
            (13.8, "Machine capabilities",   C_GOLD),
            (16.4, "One session record",     C_SKY),
        ]
        var px = 110.0
        for (start, label, col) in pillars {
            let pIn = ramp(t, start, 0.65)
            if pIn > 0.01 {
                let w = drawPill(ctx, text: label, x: px, y: 632 + (1.0 - pIn) * 14.0, font: fPill,
                                 color: col, bg: col.withAlpha(0.10), border: col.withAlpha(0.42),
                                 padX: 18, padY: 10, alpha: pIn)
                px += w + 16
            }
        }

        let qIn = ramp(t, 12.2, 0.85)
        if qIn > 0.01 {
            let qRect = CGRect(x: 110, y: 720 + (1.0 - qIn) * 18.0, width: 820, height: 106)
            drawGlassCard(ctx, rect: qRect, radius: 16, alpha: qIn, accentBorder: C_TEAL.withAlpha(0.32))
            ctx.saveGState()
            ctx.setAlpha(CGFloat(qIn))
            drawText(ctx, "Session measurement", x: 140, y: qRect.minY + 20, font: assets.ctFont(assets.bodySemi, size: 16), color: C_TEAL)
            drawText(ctx, "Observed answers, server timing, and scores under an explicit policy.", x: 140, y: qRect.minY + 50, font: assets.ctFont(assets.bodyMed, size: 22), color: C_TEXT)
            ctx.restoreGState()
        }
    }

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 02A: Quick API Tasks (20.40s -> 31.80s)
// ============================================================================

func drawScene02AQuickAPI(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 20.40, 31.80, fadeIn: 0.45, fadeOut: 0.42)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets,
                    line1: "Fresh tasks.", line2: "Sub-second precision.", enter: ramp(t, 20.6, 0.75))

    let c1In = ramp(t, 21.0, 0.7)
    let c1Rect = CGRect(x: 110, y: 300 + (1.0 - c1In) * 18.0, width: 720, height: 390)
    drawGlassCard(ctx, rect: c1Rect, radius: 22, alpha: c1In, accentBorder: C_TEAL.withAlpha(0.45))
    if c1In > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(c1In))
        drawText(ctx, "Quick API · Speed math", x: c1Rect.minX + 30, y: c1Rect.minY + 24,
                 font: assets.ctFont(assets.bodySemi, size: 17), color: C_TEAL)
        drawText(ctx, "Limit 500 ms", x: c1Rect.maxX - 30, y: c1Rect.minY + 25,
                 font: assets.ctFont(assets.monoMed, size: 15), color: C_GOLD, align: 2)

        let exprRect = CGRect(x: c1Rect.minX + 30, y: c1Rect.minY + 72, width: c1Rect.width - 60, height: 122)
        fillRoundedRect(ctx, exprRect, radius: 14, fill: C_INSET, stroke: C_BORDER_W, lineWidth: 1.2)
        drawText(ctx, "48,172,903  +  29,035,614", x: exprRect.midX, y: exprRect.minY + 42,
                 font: assets.ctFont(assets.monoMed, size: 35), color: C_TEXT, align: 1)

        let raceP = clamp01((t - 24.4) / 1.9)
        let elapsedMs = Int(round(lerp(0, 142, easeOutCubic(raceP))))
        let solved = t >= 26.3

        let barRect = CGRect(x: c1Rect.minX + 30, y: c1Rect.minY + 220, width: c1Rect.width - 60, height: 10)
        fillRoundedRect(ctx, barRect, radius: 5, fill: RGBA(hex: 0x1E2538, a: 1.0))
        let fillW = Double(barRect.width) * (solved ? 0.284 : 0.284 * easeOutCubic(raceP))
        if fillW > 2 {
            fillRoundedRect(ctx, CGRect(x: barRect.minX, y: barRect.minY, width: fillW, height: 10), radius: 5, fill: C_TEAL)
        }

        let ansIn = ramp(t, 26.1, 0.5)
        drawText(ctx, "Response", x: c1Rect.minX + 30, y: c1Rect.minY + 256, font: assets.ctFont(assets.bodyMed, size: 15), color: C_SUBTLE)
        drawText(ctx, solved ? "77,208,517" : "computing…", x: c1Rect.minX + 30, y: c1Rect.minY + 290,
                 font: assets.ctFont(assets.monoMed, size: 36), color: solved ? C_TEAL_HI : C_MUTED)

        if ansIn > 0.01 {
            drawPill(ctx, text: "Pass · \(elapsedMs) ms", x: c1Rect.maxX - 216, y: c1Rect.minY + 292,
                     font: assets.ctFont(assets.monoMed, size: 15), color: C_TEAL_HI,
                     bg: C_TEAL.withAlpha(0.14), border: C_TEAL.withAlpha(0.55), padX: 16, padY: 9, alpha: ansIn)
        }
        ctx.restoreGState()
    }

    let c2In = ramp(t, 27.0, 0.65)
    let c2Rect = CGRect(x: 860, y: 300 + (1.0 - c2In) * 16.0, width: 950, height: 180)
    drawGlassCard(ctx, rect: c2Rect, radius: 20, alpha: c2In, accentBorder: C_SKY.withAlpha(0.40))
    if c2In > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(c2In))
        drawText(ctx, "Generated token sequence", x: c2Rect.minX + 28, y: c2Rect.minY + 22, font: assets.ctFont(assets.bodySemi, size: 17), color: C_SKY)
        let seqTokens = ["k7", "m3", "p9", "r5"]
        var tx = c2Rect.minX + 28.0
        for (idx, tok) in seqTokens.enumerated() {
            let isAns = idx == 3
            let revealed = !isAns || t >= 28.2
            let col = isAns ? C_TEAL : C_TEXT
            let tw = drawPill(ctx, text: revealed ? tok : "?", x: tx, y: c2Rect.minY + 72,
                              font: assets.ctFont(assets.monoMed, size: 24), color: col,
                              bg: isAns ? C_TEAL.withAlpha(0.14) : C_INSET,
                              border: isAns ? C_TEAL.withAlpha(0.55) : C_BORDER_W, padX: 24, padY: 13)
            tx += tw + 16
        }
        drawText(ctx, "Fresh every session", x: c2Rect.maxX - 30, y: c2Rect.minY + 86,
                 font: assets.ctFont(assets.bodyReg, size: 17), color: C_MUTED, align: 2)
        ctx.restoreGState()
    }

    let c3In = ramp(t, 28.5, 0.65)
    let c3Rect = CGRect(x: 860, y: 508 + (1.0 - c3In) * 16.0, width: 950, height: 182)
    drawGlassCard(ctx, rect: c3Rect, radius: 20, alpha: c3In, accentBorder: C_TEAL.withAlpha(0.40))
    if c3In > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(c3In))
        drawText(ctx, "Exact formatting rule", x: c3Rect.minX + 28, y: c3Rect.minY + 22, font: assets.ctFont(assets.bodySemi, size: 17), color: C_TEAL)
        fillRoundedRect(ctx, CGRect(x: c3Rect.minX + 28, y: c3Rect.minY + 68, width: c3Rect.width - 56, height: 78), radius: 12, fill: C_INSET, stroke: C_TEAL.withAlpha(0.35), lineWidth: 1.2)
        drawText(ctx, "{\"keys\": 3, \"prose\": 0, \"valid_json\": true}", x: c3Rect.minX + 52, y: c3Rect.minY + 94, font: assets.ctFont(assets.monoMed, size: 23), color: C_TEAL_HI)
        ctx.restoreGState()
    }

    drawFooterNote(ctx, assets: assets,
                   text: "Quick API screening checks accuracy, formatting, and response time on freshly generated tasks.",
                   accent: C_TEAL, enter: ramp(t, 29.2, 0.65))

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 02B: Twelve Research Suites & External Consent (31.80s -> 48.10s)
// ============================================================================

func drawScene02BTwelveSuites(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 31.80, 48.10, fadeIn: 0.45, fadeOut: 0.48)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets,
                    line1: "Twelve research suites.", line2: "Server-side truth.", enter: ramp(t, 32.0, 0.75))

    let suites: [(String, String, Int)] = [
        ("01", "Native",         0),
        ("02", "Adversarial",    0),
        ("03", "Anti-Gaming",    0),
        ("04", "Agency",         0),
        ("05", "Identity",       0),
        ("06", "Autonomy",       1),
        ("07", "Intentionality", 1),
        ("08", "Values",         1),
        ("09", "Authenticity",   1),
        ("10", "Iterative",      0),
        ("11", "Governance",     1),
        ("12", "LLM-Dynamic",    2),
    ]

    let consentFocus = ramp(t, 40.3, 0.75)
    let gridX = 110.0
    let gridY = 294.0
    let cellW = 282.0
    let cellH = 166.0
    let cellGap = 16.0

    for (idx, s) in suites.enumerated() {
        let col = idx % 4
        let row = idx / 4
        let cx = gridX + Double(col) * (cellW + cellGap)
        let cy = gridY + Double(row) * (cellH + cellGap)
        let sIn = ramp(t, 32.5 + Double(idx) * 0.22, 0.45)
        let catCol: RGBA = s.2 == 0 ? C_TEAL : (s.2 == 1 ? C_GOLD : C_SKY)
        let catLbl = s.2 == 0 ? "Tier-eligible" : (s.2 == 1 ? "Self-report" : "Opt-in external")
        let isSuite12 = idx == 11
        let dimOthers = isSuite12 ? 1.0 : lerp(1.0, 0.46, consentFocus)

        let r = CGRect(x: cx, y: cy + (1.0 - sIn) * 12.0, width: cellW, height: cellH)
        let borderCol = isSuite12 && consentFocus > 0.2
            ? C_SKY.withAlpha(0.85)
            : catCol.withAlpha(0.34)
        drawGlassCard(ctx, rect: r, radius: 16, alpha: sIn * dimOthers, accentBorder: borderCol)
        if sIn > 0.01 {
            ctx.saveGState()
            ctx.setAlpha(CGFloat(sIn * dimOthers))
            drawText(ctx, s.0, x: r.minX + 20, y: r.minY + 18, font: assets.ctFont(assets.monoMed, size: 16), color: catCol)
            drawText(ctx, s.1, x: r.minX + 20, y: r.minY + 54, font: assets.ctFont(assets.displayBold, size: 26), color: C_TEXT)
            drawText(ctx, catLbl, x: r.minX + 20, y: r.maxY - 36, font: assets.ctFont(assets.bodyMed, size: 14), color: catCol.withAlpha(0.86))
            ctx.restoreGState()
        }
    }

    let legIn = ramp(t, 34.5, 0.65)
    if legIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(legIn))
        let items: [(String, RGBA)] = [
            ("Suites 1 to 5 and 10 · Tier-eligible", C_TEAL),
            ("Suites 6 to 9 and 11 · Research self-report", C_GOLD),
            ("Suite 12 · Opt-in external evaluator", C_SKY),
        ]
        var lx = 110.0
        for (txt, col) in items {
            ctx.setFillColor(col.cgColor)
            ctx.fillEllipse(in: CGRect(x: lx, y: 856, width: 10, height: 10))
            let w = drawText(ctx, txt, x: lx + 18, y: 849, font: assets.ctFont(assets.bodyMed, size: 15), color: C_MUTED)
            lx += w + 46
        }
        ctx.restoreGState()
    }

    let sbIn = ramp(t, 36.2, 0.75)
    if sbIn > 0.01 {
        let sbRect = CGRect(x: 1326, y: 294 + (1.0 - sbIn) * 16.0, width: 484, height: 248)
        drawGlassCard(ctx, rect: sbRect, radius: 20, alpha: sbIn, accentBorder: C_TEAL.withAlpha(0.45))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(sbIn))
        drawText(ctx, "Server-side boundary", x: sbRect.minX + 28, y: sbRect.minY + 22,
                 font: assets.ctFont(assets.bodySemi, size: 17), color: C_TEAL)
        let rows: [(String, String, Double)] = [
            ("Tasks",            "selected or generated per session", 36.5),
            ("Expected answers", "never leave the server",            37.3),
            ("Policy check",     "scored and timed server-side",      38.2),
        ]
        for (i, row) in rows.enumerated() {
            let rp = ramp(t, row.2, 0.5)
            if rp <= 0.01 { continue }
            let ry = sbRect.minY + 68 + Double(i) * 56.0
            if i > 0 {
                ctx.setFillColor(C_BORDER_W.withAlpha(0.16 * rp).cgColor)
                ctx.fill(CGRect(x: sbRect.minX + 28, y: ry - 10, width: sbRect.width - 56, height: 1.0))
            }
            drawText(ctx, row.0, x: sbRect.minX + 28, y: ry + 8, font: assets.ctFont(assets.bodySemi, size: 16), color: C_TEXT.withAlpha(rp))
            drawText(ctx, row.1, x: sbRect.maxX - 28, y: ry + 9, font: assets.ctFont(assets.bodyReg, size: 15), color: C_TEAL_HI.withAlpha(rp), align: 2)
        }
        ctx.restoreGState()
    }

    if consentFocus > 0.01 {
        let cgRect = CGRect(x: 1326, y: 568 + (1.0 - consentFocus) * 16.0, width: 484, height: 256)
        drawGlassCard(ctx, rect: cgRect, radius: 20, alpha: consentFocus, accentBorder: C_SKY.withAlpha(0.58))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(consentFocus))
        drawText(ctx, "Suite 12 · External data boundary", x: cgRect.minX + 28, y: cgRect.minY + 22,
                 font: assets.ctFont(assets.bodySemi, size: 17), color: C_SKY)
        drawWrappedText(ctx, "Answers are sent to an external provider only when the caller starting the session explicitly agrees.",
                        x: cgRect.minX + 28, y: cgRect.minY + 62, width: cgRect.width - 56,
                        font: assets.ctFont(assets.bodyReg, size: 20), color: C_TEXT, lineHeight: 30)

        let swRect = CGRect(x: cgRect.minX + 28, y: cgRect.maxY - 76, width: cgRect.width - 56, height: 50)
        fillRoundedRect(ctx, swRect, radius: 12, fill: C_INSET, stroke: C_SKY.withAlpha(0.45), lineWidth: 1.2)
        drawText(ctx, "external_eval_consent", x: swRect.minX + 18, y: swRect.minY + 15, font: assets.ctFont(assets.monoMed, size: 16), color: C_MUTED)
        let toggleP = ramp(t, 44.0, 0.65)
        drawText(ctx, toggleP > 0.5 ? "Opt-in required" : "Off by default", x: swRect.maxX - 18, y: swRect.minY + 15,
                 font: assets.ctFont(assets.bodySemi, size: 15), color: toggleP > 0.5 ? C_SKY : C_SUBTLE, align: 2)
        ctx.restoreGState()
    }

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 03: Signed Credentials (48.10s -> 71.20s)
// ============================================================================

func drawScene03SignedCredentials(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 48.10, 71.20, fadeIn: 0.48, fadeOut: 0.48)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets,
                    line1: "Signed. Time-limited.", line2: "Checkable.", enter: ramp(t, 48.35, 0.75))

    let cardIn = ramp(t, 48.9, 0.75)
    let cRect = CGRect(x: 110, y: 294 + (1.0 - cardIn) * 18.0, width: 840, height: 564)
    drawGlassCard(ctx, rect: cRect, radius: 22, alpha: cardIn, accentBorder: C_TEAL.withAlpha(0.48))
    if cardIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(cardIn))
        drawText(ctx, "VCP attestation credential", x: cRect.minX + 32, y: cRect.minY + 26,
                 font: assets.ctFont(assets.bodySemi, size: 17), color: C_TEAL)
        drawPill(ctx, text: "Ed25519 signed", x: cRect.maxX - 184, y: cRect.minY + 20,
                 font: assets.ctFont(assets.bodyMed, size: 14), color: C_TEAL_HI,
                 bg: C_TEAL.withAlpha(0.14), border: C_TEAL.withAlpha(0.50), padX: 14, padY: 6)

        let rows: [(String, String, Double, RGBA)] = [
            ("issuer",       "\"mettle.sh\"",                    52.6, C_TEAL_HI),
            ("policy",       "\"mettle-policy-v1\"",             53.4, C_TEXT),
            ("result",       "\"passed\"",                       54.2, C_TEAL_HI),
            ("tier",         "\"bronze\"  (Suites 1 to 5)",      55.0, C_GOLD),
            ("expires_in",   "3600s  (1 hour)",                  57.2, C_SKY),
            ("jti",          "\"cred_9f4a…c21e\"  (revocable)",  59.4, C_MUTED),
        ]
        let boxRect = CGRect(x: cRect.minX + 30, y: cRect.minY + 74, width: cRect.width - 60, height: 326)
        fillRoundedRect(ctx, boxRect, radius: 14, fill: C_INSET, stroke: C_BORDER_W)
        for (i, r) in rows.enumerated() {
            let rp = ramp(t, r.2, 0.45)
            let ry = boxRect.minY + 22 + Double(i) * 48.0
            drawText(ctx, "\"\(r.0)\":", x: boxRect.minX + 26, y: ry, font: assets.ctFont(assets.monoMed, size: 19), color: C_SUBTLE.withAlpha(0.35 + 0.65 * rp))
            drawText(ctx, r.1, x: boxRect.minX + 216, y: ry, font: assets.ctFont(assets.monoMed, size: 19), color: r.3.withAlpha(0.25 + 0.75 * rp))
        }

        let sigIn = ramp(t, 51.4, 0.75)
        if sigIn > 0.01 {
            let sRect = CGRect(x: cRect.minX + 30, y: cRect.minY + 424, width: cRect.width - 60, height: 112)
            fillRoundedRect(ctx, sRect, radius: 14, fill: C_TEAL.withAlpha(0.08), stroke: C_TEAL.withAlpha(0.45 * sigIn), lineWidth: 1.4)
            drawText(ctx, "Offline signature check", x: sRect.minX + 24, y: sRect.minY + 20, font: assets.ctFont(assets.bodySemi, size: 16), color: C_TEAL.withAlpha(sigIn))
            drawText(ctx, "Verifies who issued the record and detects any alteration.", x: sRect.minX + 24, y: sRect.minY + 52, font: assets.ctFont(assets.bodyMed, size: 21), color: C_TEXT.withAlpha(sigIn))
        }
        ctx.restoreGState()
    }

    let expIn = ramp(t, 56.8, 0.75)
    let eRect = CGRect(x: 984, y: 294 + (1.0 - expIn) * 18.0, width: 826, height: 222)
    drawGlassCard(ctx, rect: eRect, radius: 22, alpha: expIn, accentBorder: C_SKY.withAlpha(0.45))
    if expIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(expIn))
        drawText(ctx, "Lifetime and revocation", x: eRect.minX + 30, y: eRect.minY + 22, font: assets.ctFont(assets.bodySemi, size: 17), color: C_SKY)

        let dCx = eRect.minX + 102.0
        let dCy = eRect.minY + 132.0
        let dR  = 54.0
        ctx.setStrokeColor(RGBA(hex: 0x1E2538, a: 1.0).cgColor)
        ctx.setLineWidth(7.0)
        ctx.strokeEllipse(in: CGRect(x: dCx - dR, y: dCy - dR, width: dR * 2, height: dR * 2))

        let sweep = -Double.pi * 0.5 + Double.pi * 2.0 * (0.75 + 0.15 * sin(t * 0.6))
        ctx.setStrokeColor(C_SKY.cgColor)
        ctx.setLineWidth(7.0)
        ctx.setLineCap(.round)
        ctx.beginPath()
        ctx.addArc(center: CGPoint(x: dCx, y: dCy), radius: CGFloat(dR), startAngle: CGFloat(-Double.pi * 0.5), endAngle: CGFloat(sweep), clockwise: false)
        ctx.strokePath()
        drawText(ctx, "60m", x: dCx, y: dCy - 12, font: assets.ctFont(assets.monoMed, size: 22), color: C_TEXT, align: 1)

        drawText(ctx, "Expires after one hour", x: eRect.minX + 190, y: eRect.minY + 76, font: assets.ctFont(assets.displayBold, size: 28), color: C_TEXT)
        drawWrappedText(ctx, "Carries a unique identifier (JTI) whose revocation status can be checked against the METTLE server.",
                        x: eRect.minX + 190, y: eRect.minY + 118, width: eRect.width - 220,
                        font: assets.ctFont(assets.bodyReg, size: 18), color: C_MUTED, lineHeight: 26)
        ctx.restoreGState()
    }

    let tierIn = ramp(t, 62.3, 0.75)
    let tRect = CGRect(x: 984, y: 540 + (1.0 - tierIn) * 18.0, width: 826, height: 318)
    drawGlassCard(ctx, rect: tRect, radius: 22, alpha: tierIn, accentBorder: C_GOLD.withAlpha(0.45))
    if tierIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(tierIn))
        drawText(ctx, "Current policy · Tier boundary", x: tRect.minX + 30, y: tRect.minY + 22, font: assets.ctFont(assets.bodySemi, size: 17), color: C_GOLD)

        let tiers: [(String, String, Bool)] = [
            ("Bronze", "Highest tier available today · Suites 1 to 5",         true),
            ("Silver", "Not issued · self-report suites excluded",           false),
            ("Gold",   "Not issued · self-report suites excluded",           false),
        ]
        for (i, tr) in tiers.enumerated() {
            let ry = tRect.minY + 66 + Double(i) * 66.0
            let rr = CGRect(x: tRect.minX + 28, y: ry, width: tRect.width - 56, height: 54)
            if tr.2 {
                fillRoundedRect(ctx, rr, radius: 12,
                                fill: C_TEAL.withAlpha(0.11),
                                stroke: C_TEAL.withAlpha(0.58), lineWidth: 1.5)
            } else if i > 1 {
                ctx.setFillColor(C_BORDER_W.withAlpha(0.16).cgColor)
                ctx.fill(CGRect(x: rr.minX + 12, y: ry - 6, width: rr.width - 24, height: 1.0))
            }
            drawText(ctx, tr.0, x: rr.minX + 20, y: rr.minY + 14, font: assets.ctFont(assets.displayMed, size: 20), color: tr.2 ? C_TEAL_HI : C_SUBTLE)
            drawText(ctx, tr.1, x: rr.minX + 146, y: rr.minY + 16, font: assets.ctFont(assets.bodyReg, size: 17), color: tr.2 ? C_TEXT : C_SUBTLE)
        }

        drawText(ctx, "Summarises passed suites; certifies no property from a suite name.",
                 x: tRect.minX + 30, y: tRect.maxY - 38, font: assets.ctFont(assets.bodyMed, size: 16.5), color: C_GOLD)
        ctx.restoreGState()
    }

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 04: Honest Boundaries (71.20s -> 99.10s)
// ============================================================================

func drawScene04HonestBoundaries(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 71.20, 99.10, fadeIn: 0.48, fadeOut: 0.48)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets,
                    line1: "Evidence stays", line2: "clearly bounded.", enter: ramp(t, 71.45, 0.75))

    let lIn = ramp(t, 75.5, 0.75)
    let lRect = CGRect(x: 110, y: 296 + (1.0 - lIn) * 18.0, width: 830, height: 394)
    drawGlassCard(ctx, rect: lRect, radius: 22, alpha: lIn, accentBorder: C_GOLD.withAlpha(0.45))
    if lIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(lIn))
        drawText(ctx, "A suite score cannot establish", x: lRect.minX + 30, y: lRect.minY + 24,
                 font: assets.ctFont(assets.bodySemi, size: 18), color: C_GOLD)

        // Subtle cross hairlines instead of nested card-in-card boxes
        ctx.setFillColor(C_GOLD.withAlpha(0.20).cgColor)
        ctx.fill(CGRect(x: lRect.minX + 30, y: lRect.minY + 226, width: lRect.width - 60, height: 1.0))
        ctx.fill(CGRect(x: lRect.midX, y: lRect.minY + 86, width: 1.0, height: 276))

        let bounds: [(String, Double)] = [
            ("Freedom",       78.2),
            ("Agency",        79.2),
            ("Consciousness", 80.1),
            ("Identity",      81.1),
        ]
        let bw = 385.0
        let bh = 140.0
        for (i, b) in bounds.enumerated() {
            let col = i % 2
            let row = i / 2
            let bp = ramp(t, b.1, 0.5)
            if bp <= 0.01 { continue }
            let bx = lRect.minX + 34.0 + Double(col) * (bw + 16.0)
            let by = lRect.minY + 86.0 + Double(row) * (bh + 16.0)
            drawText(ctx, b.0, x: bx + 16, y: by + 44, font: assets.ctFont(assets.displayBold, size: 36), color: C_TEXT.withAlpha(bp))
        }
        ctx.restoreGState()
    }

    let rIn = ramp(t, 83.4, 0.75)
    let rRect = CGRect(x: 970, y: 296 + (1.0 - rIn) * 18.0, width: 840, height: 394)
    drawGlassCard(ctx, rect: rRect, radius: 22, alpha: rIn, accentBorder: C_TEAL.withAlpha(0.40))
    if rIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(rIn))
        drawText(ctx, "Governance metadata · Self-report boundary", x: rRect.minX + 30, y: rRect.minY + 24,
                 font: assets.ctFont(assets.bodySemi, size: 17), color: C_TEAL)

        let vcpRect = CGRect(x: rRect.minX + 30, y: rRect.minY + 72, width: rRect.width - 60, height: 196)
        fillRoundedRect(ctx, vcpRect, radius: 14, fill: C_INSET, stroke: C_GOLD.withAlpha(0.55), lineWidth: 1.4)
        drawText(ctx, "Value Context Protocol", x: vcpRect.minX + 24, y: vcpRect.minY + 20, font: assets.ctFont(assets.bodySemi, size: 16), color: C_GOLD)
        drawPill(ctx, text: "Caller-provided · Unverified", x: vcpRect.maxX - 270, y: vcpRect.minY + 15,
                 font: assets.ctFont(assets.bodySemi, size: 14), color: C_GOLD,
                 bg: C_GOLD.withAlpha(0.12), border: C_GOLD.withAlpha(0.55), padX: 14, padY: 6)
        drawText(ctx, "declared_policy:     \"oversight-v1\"", x: vcpRect.minX + 24, y: vcpRect.minY + 74, font: assets.ctFont(assets.monoReg, size: 18), color: C_MUTED)
        drawText(ctx, "verified_by_mettle:  false", x: vcpRect.minX + 24, y: vcpRect.minY + 110, font: assets.ctFont(assets.monoMed, size: 18), color: C_GOLD)
        drawText(ctx, "Transparently carried in the record; never verified by challenge score.", x: vcpRect.minX + 24, y: vcpRect.minY + 150, font: assets.ctFont(assets.bodyReg, size: 16), color: C_SUBTLE)

        ctx.setFillColor(C_BORDER_W.withAlpha(0.16).cgColor)
        ctx.fill(CGRect(x: rRect.minX + 30, y: rRect.minY + 292, width: rRect.width - 60, height: 1.0))
        drawWrappedText(ctx, "Research questions guide inquiry while scores record only session performance.",
                        x: rRect.minX + 30, y: rRect.minY + 310, width: rRect.width - 60,
                        font: assets.ctFont(assets.bodyMed, size: 19), color: C_TEXT, lineHeight: 26)
        ctx.restoreGState()
    }

    let botIn = ramp(t, 90.0, 0.75)
    if botIn > 0.01 {
        let bRect = CGRect(x: 110, y: 720 + (1.0 - botIn) * 16.0, width: 1700, height: 158)
        drawGlassCard(ctx, rect: bRect, radius: 20, alpha: botIn, accentBorder: C_SKY.withAlpha(0.42))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(botIn))
        drawText(ctx, "Relying-party responsibility: pair with controls proportionate to the stakes",
                 x: bRect.minX + 32, y: bRect.minY + 22, font: assets.ctFont(assets.bodySemi, size: 17), color: C_SKY)

        let pills: [(String, Double, RGBA)] = [
            ("Research comparison",           91.0, C_TEAL),
            ("Low-risk sandboxes",            92.2, C_TEAL),
            ("Identity requires own proof",   94.5, C_GOLD),
            ("Privileged access own gates",   96.0, C_GOLD),
        ]
        var px = bRect.minX + 32.0
        for (txt, st, col) in pills {
            let sp = ramp(t, st, 0.5)
            if sp <= 0.01 { continue }
            let w = drawPill(ctx, text: txt, x: px, y: bRect.minY + 72, font: assets.ctFont(assets.bodyMed, size: 19),
                             color: C_TEXT, bg: C_INSET, border: col.withAlpha(0.45), padX: 22, padY: 14, alpha: sp)
            px += w + 18
        }
        ctx.restoreGState()
    }

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 05: Explore METTLE (99.10s -> 120.00s)
// ============================================================================

func drawScene05ExploreMettle(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 99.10, TOTAL_DURATION, fadeIn: 0.50, fadeOut: 1.2)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    let astroIn = ramp(t, 99.4, 1.2)
    drawMettleAstrolabe(ctx, cx: 1420, cy: 525, radius: 280 * (0.90 + 0.10 * astroIn),
                        t: t, assets: assets, alpha: astroIn, ringBoosts: (1.08, 1.0, 1.0))

    let titleIn = ramp(t, 99.6, 0.85)
    let dy = (1.0 - titleIn) * 24.0
    drawText(ctx, "Measure your", x: 110, y: 174 + dy, font: assets.ctFont(assets.displayBold, size: 86), color: C_TEXT.withAlpha(titleIn), tracking: -2.4)
    drawText(ctx, "mettle.", x: 110, y: 266 + dy, font: assets.ctFont(assets.displayBold, size: 86), color: C_TEAL.withAlpha(titleIn), tracking: -2.4)
    drawAccentRule(ctx, x: 110, y: 380, width: 120, progress: ramp(t, 100.4, 0.8))
    drawText(ctx, "Open source under the Apache 2.0 licence.", x: 110, y: 404 + dy, font: assets.ctFont(assets.bodyReg, size: 22), color: C_MUTED.withAlpha(titleIn))

    let cliIn = ramp(t, 103.0, 0.75)
    let apiIn = ramp(t, 107.0, 0.75)

    if cliIn > 0.01 {
        let r1 = CGRect(x: 110, y: 462 + (1.0 - cliIn) * 16.0, width: 452, height: 158)
        drawGlassCard(ctx, rect: r1, radius: 18, alpha: cliIn, accentBorder: C_TEAL.withAlpha(0.40))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(cliIn))
        drawText(ctx, "Local CLI · Unsigned", x: r1.minX + 24, y: r1.minY + 20, font: assets.ctFont(assets.bodySemi, size: 16), color: C_TEAL)
        fillRoundedRect(ctx, CGRect(x: r1.minX + 24, y: r1.minY + 54, width: r1.width - 48, height: 48), radius: 10, fill: C_INSET, stroke: C_BORDER_W)
        drawText(ctx, "$ pip install mettle-verifier", x: r1.minX + 38, y: r1.minY + 67, font: assets.ctFont(assets.monoMed, size: 18), color: C_TEAL_HI)
        drawText(ctx, "Local screening without a server.", x: r1.minX + 24, y: r1.minY + 116, font: assets.ctFont(assets.bodyReg, size: 16), color: C_MUTED)
        ctx.restoreGState()
    }

    if apiIn > 0.01 {
        let r2 = CGRect(x: 586, y: 462 + (1.0 - apiIn) * 16.0, width: 452, height: 158)
        drawGlassCard(ctx, rect: r2, radius: 18, alpha: apiIn, accentBorder: C_GOLD.withAlpha(0.42))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(apiIn))
        drawText(ctx, "Server API · Signed", x: r2.minX + 24, y: r2.minY + 20, font: assets.ctFont(assets.bodySemi, size: 16), color: C_GOLD)
        fillRoundedRect(ctx, CGRect(x: r2.minX + 24, y: r2.minY + 54, width: r2.width - 48, height: 48), radius: 10, fill: C_INSET, stroke: C_BORDER_W)
        drawText(ctx, "POST /api/mettle/sessions", x: r2.minX + 38, y: r2.minY + 67, font: assets.ctFont(assets.monoMed, size: 18), color: C_TEXT)
        drawText(ctx, "Time-limited, revocable VCP credentials.", x: r2.minX + 24, y: r2.minY + 116, font: assets.ctFont(assets.bodyReg, size: 16), color: C_MUTED)
        ctx.restoreGState()
    }

    let urlIn = ramp(t, 112.4, 0.85)
    if urlIn > 0.01 {
        let yUrl = 684.0 + (1.0 - urlIn) * 14.0
        let w = drawPill(ctx, text: "mettle.sh", x: 110, y: yUrl,
                         font: assets.ctFont(assets.monoMed, size: 28), color: C_TEAL_HI,
                         bg: RGBA(hex: 0x0E1624, a: 0.92), border: C_TEAL.withAlpha(0.60), padX: 30, padY: 16, alpha: urlIn)
        drawText(ctx, "Source, integration guide & live challenges  ·  Creed Space",
                 x: 110 + w + 26, y: yUrl + 20, font: assets.ctFont(assets.bodyReg, size: 21), color: C_MUTED.withAlpha(urlIn))
    }

    ctx.restoreGState()
}

// MARK: - Master Frame Renderer

func renderFrame(_ ctx: CGContext, frame: Int, backdrop: SilkWaveBackdrop, assets: Assets) {
    let t = Double(frame) / FPS

    ctx.saveGState()
    ctx.translateBy(x: 0, y: CGFloat(H))
    ctx.scaleBy(x: 1, y: -1)

    backdrop.draw(ctx, t: t, assets: assets)

    if t < 20.5               { drawScene01ReverseQuestion(ctx, t: t, assets: assets) }
    if t >= 20.3 && t < 31.9  { drawScene02AQuickAPI(ctx, t: t, assets: assets) }
    if t >= 31.7 && t < 48.2  { drawScene02BTwelveSuites(ctx, t: t, assets: assets) }
    if t >= 48.0 && t < 71.3  { drawScene03SignedCredentials(ctx, t: t, assets: assets) }
    if t >= 71.1 && t < 99.2  { drawScene04HonestBoundaries(ctx, t: t, assets: assets) }
    if t >= 99.0              { drawScene05ExploreMettle(ctx, t: t, assets: assets) }

    drawGlobalChrome(ctx, t: t, assets: assets)
    ctx.restoreGState()
}

// Two readings of the same profile. Leave the centre clear for the real play control.
func drawPoster(_ ctx: CGContext) {
    ctx.saveGState()
    ctx.translateBy(x: 960, y: 540)
    ctx.scaleBy(x: 1, y: -1)
    let ground = CGGradient(colorsSpace: colorSpace, colors: [
        RGBA(hex: 0x132D37).cgColor, RGBA(hex: 0x060E18).cgColor
    ] as CFArray, locations: [0, 1])!
    ctx.drawRadialGradient(ground, startCenter: .zero, startRadius: 0,
                           endCenter: .zero, endRadius: 990, options: .drawsAfterEndLocation)
    for tick in 0..<60 {
        ctx.rotate(by: .pi / 30)
        let major = tick % 5 == 0
        ctx.setLineWidth(major ? 4 : 2)
        ctx.setStrokeColor(C_TEAL_HI.withAlpha(major ? 0.84 : 0.46).cgColor)
        ctx.strokeLineSegments(between: [CGPoint(x: 0, y: -232), CGPoint(x: 0, y: major ? -201 : -218)])
    }
    for side in [1.0, -1.0] {
        ctx.saveGState()
        ctx.scaleBy(x: side, y: 1)
        let ink = side > 0 ? C_TEAL_HI : C_SKY
        for line in 0...40 {
            let t = Double(line) / 40
            let path = CGMutablePath()
            path.move(to: CGPoint(x: -1050, y: -590 + 160*t))
            func curve(_ a: Double, _ b: Double, _ c: Double, _ d: Double, _ x: Double, _ y: Double) {
                path.addCurve(to: CGPoint(x: x, y: y), control1: CGPoint(x: a, y: b),
                              control2: CGPoint(x: c, y: d))
            }
            curve(-712,-628, -340-370*t,-505, -363-60*t,-204)
            curve(-366,-159, -404,-161, -375,-115)
            curve(-351,-70, -281-110*t,-9, -286-112*t,9)
            curve(-291-112*t,35, -362,30, -349,61)
            curve(-332,93, -330,100, -369-65*t,116)
            curve(-334,128, -330,147, -364-33*t,170)
            curve(-390,189, -321-67*t,265, -416-50*t,284)
            curve(-475,296, -626-160*t,230, -561-190*t,578)
            ctx.addPath(path)
            ctx.setLineWidth(line == 0 ? 6 : 3.2)
            ctx.setStrokeColor(ink.withAlpha(line == 0 ? 1 : 0.84 * (1-t) + 0.08).cgColor)
            ctx.strokePath()
            ctx.translateBy(x: -16, y: 1)
        }
        ctx.restoreGState()
    }
    ctx.restoreGState()
}

// MARK: - Image Export Helpers

func savePNG(_ img: CGImage, to path: String) {
    let url = URL(fileURLWithPath: path)
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        fatalError("Cannot create PNG destination: \(path)")
    }
    CGImageDestinationAddImage(dest, img, nil)
    if !CGImageDestinationFinalize(dest) {
        fatalError("Failed to finalize PNG: \(path)")
    }
}

// MARK: - CLI Entry Point

let args = CommandLine.arguments
var mode = "stills"
var assetsDir = ""
var outDir = ""
var posterPath = ""
var startFrame = 0
var endFrame = TOTAL_FRAMES

var ai = 1
while ai < args.count {
    switch args[ai] {
    case "--stills": mode = "stills"
    case "--pipe": mode = "pipe"
    case "--poster-only": mode = "poster-only"
    case "--assets":
        ai += 1
        if ai < args.count { assetsDir = args[ai] }
    case "--out":
        ai += 1
        if ai < args.count { outDir = args[ai] }
    case "--poster":
        ai += 1
        if ai < args.count { posterPath = args[ai] }
    case "--frames":
        ai += 1
        if ai < args.count, let n = Int(args[ai]) { endFrame = min(TOTAL_FRAMES, max(1, n)) }
    case "--start-frame":
        ai += 1
        if ai < args.count, let n = Int(args[ai]) { startFrame = min(TOTAL_FRAMES, max(0, n)) }
    case "--end-frame":
        ai += 1
        if ai < args.count, let n = Int(args[ai]) { endFrame = min(TOTAL_FRAMES, max(0, n)) }
    default: break
    }
    ai += 1
}

if assetsDir.isEmpty && !(mode == "poster-only" && !posterPath.isEmpty) {
    fputs("Usage: render_trailer --assets <dir> [--stills --out <dir> | --pipe | --poster <png>]\n", stderr)
    exit(2)
}

let bytesPerRow = W * 4
let byteCount = bytesPerRow * H
let buffer = UnsafeMutableRawPointer.allocate(byteCount: byteCount, alignment: 64)
defer { buffer.deallocate() }

let ctx = CGContext(
    data: buffer, width: W, height: H, bitsPerComponent: 8, bytesPerRow: bytesPerRow,
    space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
)!
ctx.setAllowsAntialiasing(true)
ctx.setShouldAntialias(true)
ctx.setAllowsFontSmoothing(true)
ctx.setShouldSmoothFonts(true)
ctx.interpolationQuality = .low

if !posterPath.isEmpty {
    drawPoster(ctx)
    if let img = ctx.makeImage() {
        savePNG(img, to: posterPath)
        fputs("Saved poster PNG to \(posterPath)\n", stderr)
    }
    if mode == "poster-only" { exit(0) }
}

let assets = Assets(assetsDir: assetsDir)
let backdrop = SilkWaveBackdrop()

if mode == "stills" {
    let stillsDir = outDir.isEmpty ? (assetsDir + "/stills") : outDir
    try? FileManager.default.createDirectory(atPath: stillsDir, withIntermediateDirectories: true)
    let samples: [(String, Double)] = [
        ("01a-checkbox",    2.6),
        ("01b-hero",       18.0),
        ("02a-quick",      29.8),
        ("02b-suites",     45.5),
        ("03-credential",  67.0),
        ("04-boundaries",  96.5),
        ("05-close",      116.5),
    ]
    let t0 = Date()
    for (name, sec) in samples {
        let f = Int(round(sec * FPS))
        renderFrame(ctx, frame: f, backdrop: backdrop, assets: assets)
        if let img = ctx.makeImage() {
            savePNG(img, to: "\(stillsDir)/\(name).png")
        }
    }
    let dt = Date().timeIntervalSince(t0)
    fputs(String(format: "Rendered %d stills in %.2fs (%.1f ms/frame)\n", samples.count, dt, (dt / Double(samples.count)) * 1000.0), stderr)
} else if mode == "pipe" {
    // Strictly single-threaded per process to avoid macOS CoreGraphics/CoreText
    // concurrent rasterizer races that corrupt rounded-rect corners and edges.
    // Parallelize across independent OS processes with --start-frame / --end-frame.
    let stdoutFd = FileHandle.standardOutput.fileDescriptor
    let t0 = Date()
    let totalCount = max(0, endFrame - startFrame)
    var rendered = 0
    for f in startFrame..<endFrame {
        autoreleasepool {
            renderFrame(ctx, frame: f, backdrop: backdrop, assets: assets)
        }
        var written = 0
        while written < byteCount {
            let n = write(stdoutFd, buffer.advanced(by: written), byteCount - written)
            if n <= 0 {
                fputs("Pipe closed early at frame \(f)\n", stderr)
                exit(1)
            }
            written += n
        }
        rendered += 1
        if rendered % 300 == 0 || f + 1 >= endFrame {
            let elapsed = Date().timeIntervalSince(t0)
            let fpsNow = elapsed > 0.01 ? Double(rendered) / elapsed : 0
            fputs(String(format: "Shard [%d..%d] %d/%d (%.1f%%) — %.1f fps\n",
                         startFrame, endFrame, rendered, totalCount,
                         Double(rendered) * 100.0 / Double(max(1, totalCount)), fpsNow), stderr)
        }
    }
}
