import Foundation
import CoreGraphics
import CoreText
import ImageIO
import UniformTypeIdentifiers

// ============================================================================
// METTLE Explainer Film — Procedural 1080p CoreGraphics / CoreText Renderer
// 100% project-authored, deterministic, zero AI video or images.
// Word-synced to the approved October 2026 Gemini 3.8 narration & Lyria score.
// ============================================================================

let W: Int = 1920
let H: Int = 1080
let FPS: Double = 30.0
let TOTAL_DURATION: Double = 371.06666666666666
let TOTAL_FRAMES: Int = 11132 // 371.0667s @ 30fps exact match to approved audio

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

func drawSceneHeader(_ ctx: CGContext, assets: Assets, eyebrow: String, line1: String, line2: String? = nil,
                     line2Accent: Bool = true, x: Double = 110, y: Double = 104, size: CGFloat = 62,
                     enter: Double = 1.0) {
    let dy = (1.0 - enter) * 24.0
    let fEye = assets.ctFont(assets.monoMed, size: 16)
    let fH2  = assets.ctFont(assets.displayBold, size: size)

    drawText(ctx, eyebrow, x: x, y: y + dy, font: fEye, color: C_TEAL.withAlpha(0.90), tracking: 3.2)
    drawText(ctx, line1, x: x, y: y + 30 + dy, font: fH2, color: C_TEXT, tracking: -1.6)
    if let l2 = line2 {
        drawText(ctx, l2, x: x, y: y + 30 + Double(size) * 1.12 + dy, font: fH2,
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
    ChapterInfo(id: "01-hook",        label: "01 · THE REVERSE QUESTION",   start: 0.00,    end: 33.30),
    ChapterInfo(id: "02-what",        label: "02 · A BOUNDED EXPERIMENT",   start: 33.30,   end: 68.37),
    ChapterInfo(id: "03-challenges",  label: "03 · INSIDE A CHALLENGE",     start: 68.37,   end: 109.10),
    ChapterInfo(id: "04-suites",      label: "04 · TWELVE RESEARCH LENSES", start: 109.10,  end: 146.87),
    ChapterInfo(id: "05-questions",   label: "05 · QUESTIONS & EVIDENCE",   start: 146.87,  end: 183.77),
    ChapterInfo(id: "06-governance",  label: "06 · GOVERNANCE CLAIMS",      start: 183.77,  end: 220.67),
    ChapterInfo(id: "07-controls",    label: "07 · INTEGRITY CONTROLS",     start: 220.67,  end: 257.73),
    ChapterInfo(id: "08-credentials", label: "08 · A PORTABLE RESULT",      start: 257.73,  end: 300.07),
    ChapterInfo(id: "09-uses",        label: "09 · EVIDENCE AT WORK",       start: 300.07,  end: 335.30),
    ChapterInfo(id: "10-close",       label: "10 · EXPLORE METTLE",         start: 335.30,  end: TOTAL_DURATION),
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
    let fSub   = assets.ctFont(assets.monoReg, size: 13.5)
    drawText(ctx, "METTLE", x: 128, y: 52, font: fBrand, color: C_TEXT.withAlpha(0.94), tracking: 2.6)
    drawText(ctx, "/  INVERSE TURING PROTOCOL", x: 226, y: 55, font: fSub, color: C_MUTED.withAlpha(0.76), tracking: 1.8)

    if let ch = CHAPTERS.first(where: { t >= $0.start && t < $0.end }) ?? CHAPTERS.last {
        drawText(ctx, ch.label, x: Double(W) - 80, y: 55, font: fSub, color: C_TEAL.withAlpha(0.76), tracking: 2.0, align: 2)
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
// MARK: - Scene 01: The Reverse Question (0.00s -> 33.30s)
// ============================================================================

func drawScene01ReverseQuestion(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 0.0, 33.30, fadeIn: 0.9, fadeOut: 0.85)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    // Phase 1 (0.8s..6.8s): Familiar human checkbox fades out as METTLE reverses the question
    let checkboxIn = ramp(t, 0.8, 0.9)
    let checkboxOut = 1.0 - smoothstep(6.2, 7.6, t)
    let cbAlpha = checkboxIn * checkboxOut
    if cbAlpha > 0.01 {
        let cbRect = CGRect(x: 110, y: 390 + (1.0 - checkboxIn) * 20.0, width: 520, height: 124)
        drawGlassCard(ctx, rect: cbRect, radius: 18, alpha: cbAlpha * 0.92, accentBorder: C_BORDER_W)
        ctx.saveGState()
        ctx.setAlpha(CGFloat(cbAlpha))
        // Checkbox square
        let sq = CGRect(x: 146, y: cbRect.minY + 38, width: 48, height: 48)
        fillRoundedRect(ctx, sq, radius: 8, fill: C_INSET, stroke: C_MUTED.withAlpha(0.65), lineWidth: 2.0)
        // Animated checkmark at 2.8s
        let checkP = ramp(t, 2.6, 0.5)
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
        drawText(ctx, "CONVENTIONAL CAPTCHA · DECADES OLD", x: 218, y: cbRect.minY + 76, font: assets.ctFont(assets.monoReg, size: 13.5), color: C_SUBTLE, tracking: 1.5)
        ctx.restoreGState()
    }

    // Astrolabe rises as METTLE enters (6.6s) and stays luminous throughout
    let astroIn = ramp(t, 6.2, 1.8)
    let b1 = 0.78 + 0.50 * ramp(t, 10.2, 0.9) * (1.0 - 0.30 * ramp(t, 16.5, 1.2))
    let b2 = 0.70 + 0.55 * ramp(t, 21.7, 0.9) * (1.0 - 0.30 * ramp(t, 27.5, 1.2))
    let b3 = 0.72 + 0.55 * ramp(t, 28.3, 0.9)
    drawMettleAstrolabe(ctx, cx: 1390, cy: 520, radius: 285 * (0.86 + 0.14 * astroIn),
                        t: t, assets: assets, alpha: max(0.28 * ramp(t, 0.4, 1.5), astroIn), ringBoosts: (b1, b2, b3))

    // Main METTLE Hero Title Stack (enters cleanly at 6.8s when "METTLE approaches..." begins)
    let heroIn = ramp(t, 6.8, 1.1)
    if heroIn > 0.01 {
        let dy = (1.0 - heroIn) * 30.0
        let fEye  = assets.ctFont(assets.monoMed, size: 17)
        let fH1   = assets.ctFont(assets.displayBold, size: 92)
        let fLead = assets.ctFont(assets.bodyReg, size: 27)
        let fPill = assets.ctFont(assets.monoMed, size: 15.5)

        drawText(ctx, "AN EXPERIMENTAL REVERSE CAPTCHA", x: 110, y: 204 + dy, font: fEye,
                 color: C_TEAL.withAlpha(0.92 * heroIn), tracking: 3.6)
        drawText(ctx, "Measure your", x: 110, y: 252 + dy, font: fH1, color: C_TEXT.withAlpha(heroIn), tracking: -2.6)
        drawText(ctx, "mettle.", x: 110, y: 350 + dy, font: fH1, color: C_TEAL.withAlpha(heroIn), tracking: -2.6)

        drawAccentRule(ctx, x: 110, y: 474, width: 120, progress: ramp(t, 7.8, 0.9))

        let leadIn = ramp(t, 10.2, 1.0)
        if leadIn > 0.01 {
            drawWrappedText(ctx, "Challenges designed around machine capabilities, observing how a respondent performs in a bounded session.",
                            x: 110, y: 504 + (1.0 - leadIn) * 16.0, width: 760,
                            font: fLead, color: C_MUTED.withAlpha(leadIn), lineHeight: 40)
        }

        // Three kinetic pillars synced to spoken concepts (14.2s, 21.7s, 28.3s)
        let pillars: [(Double, String, RGBA)] = [
            (13.8, "OBSERVED PERFORMANCE", C_TEAL),
            (21.5, "BOUNDED INTERACTION",  C_GOLD),
            (28.2, "ONE SESSION RECORD",   C_SKY),
        ]
        var px = 110.0
        for (start, label, col) in pillars {
            let pIn = ramp(t, start, 0.7)
            if pIn > 0.01 {
                let w = drawPill(ctx, text: label, x: px, y: 636 + (1.0 - pIn) * 14.0, font: fPill,
                                 color: col, bg: col.withAlpha(0.10), border: col.withAlpha(0.42),
                                 padX: 18, padY: 10, alpha: pIn)
                px += w + 16
            }
        }

        // Question callout bar at 17.8s
        let qIn = ramp(t, 17.7, 0.9)
        if qIn > 0.01 {
            let qRect = CGRect(x: 110, y: 724 + (1.0 - qIn) * 18.0, width: 820, height: 106)
            drawGlassCard(ctx, rect: qRect, radius: 16, alpha: qIn, accentBorder: C_TEAL.withAlpha(0.32))
            ctx.saveGState()
            ctx.setAlpha(CGFloat(qIn))
            drawText(ctx, "THE EXPERIMENTAL QUESTION", x: 140, y: qRect.minY + 22, font: assets.ctFont(assets.monoMed, size: 13), color: C_TEAL, tracking: 2.2)
            drawText(ctx, "What can a bounded session tell us about observed behaviour?", x: 140, y: qRect.minY + 50, font: assets.ctFont(assets.bodyMed, size: 24), color: C_TEXT)
            ctx.restoreGState()
        }
    }

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 02: A Bounded Experiment (33.30s -> 68.37s)
// ============================================================================

func drawScene02BoundedExperiment(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 33.30, 68.37)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    let hIn = ramp(t, 33.6, 0.9)
    drawSceneHeader(ctx, assets: assets, eyebrow: "02  /  A BOUNDED EXPERIMENT",
                    line1: "One session.", line2: "An explicit frame of reference.", enter: hIn)

    // Acronym Expansion Strip (34.1s -> 40.4s)
    let letters: [(String, String, Double)] = [
        ("M", "Machine",         34.8),
        ("E", "Evaluation",      35.4),
        ("T", "Through",         36.1),
        ("T", "Turing-inverse",  36.8),
        ("L", "Logic",           38.4),
        ("E", "Examination",     39.0),
    ]
    let acrY = 304.0
    var ax = 110.0
    let boxW = 272.0
    let gap = 13.5
    for (ch, word, st) in letters {
        let p = ramp(t, st, 0.55)
        let active = ramp(t, st, 0.3) * (1.0 - 0.55 * ramp(t, 41.2, 0.8))
        let r = CGRect(x: ax, y: acrY + (1.0 - p) * 14.0, width: boxW, height: 84)
        drawGlassCard(ctx, rect: r, radius: 14, alpha: p,
                      accentBorder: active > 0.4 ? C_TEAL.withAlpha(0.48) : C_BORDER_W)
        if p > 0.01 {
            ctx.saveGState()
            ctx.setAlpha(CGFloat(p))
            drawText(ctx, ch, x: r.minX + 20, y: r.minY + 18, font: assets.ctFont(assets.displayBold, size: 38), color: C_TEAL)
            drawText(ctx, word, x: r.minX + 68, y: r.minY + 30, font: assets.ctFont(assets.bodyMed, size: 21), color: C_TEXT)
            ctx.restoreGState()
        }
        ax += boxW + gap
    }

    // Explicit Frame-of-Reference Pipeline (41.3s -> 53.0s)
    let pipeIn = ramp(t, 41.8, 0.9)
    if pipeIn > 0.01 {
        let frameRect = CGRect(x: 110, y: 422 + (1.0 - pipeIn) * 18.0, width: 1700, height: 222)
        drawGlassCard(ctx, rect: frameRect, radius: 22, alpha: pipeIn, accentBorder: C_TEAL.withAlpha(0.28))

        ctx.saveGState()
        ctx.setAlpha(CGFloat(pipeIn))
        drawText(ctx, "EXPLICIT FRAME OF REFERENCE · NAMED, VERSIONED POLICY",
                 x: frameRect.minX + 30, y: frameRect.minY + 22,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD, tracking: 2.2)

        let nodes: [(String, String, String, Double, RGBA)] = [
            ("01", "Policy",         "named · versioned",      43.8, C_GOLD),
            ("02", "Challenge",      "generated per session",  46.8, C_TEAL),
            ("03", "Response",       "submitted under clock",  48.1, C_SKY),
            ("04", "Interpretation", "bounded to conditions",  49.4, C_TEAL_HI),
        ]
        let nodeW = 365.0
        let nodeGap = 56.0
        let startX = frameRect.minX + 32.0
        let nodeY = frameRect.minY + 66.0

        // Connecting rails + animated pulse
        for i in 0..<3 {
            let x1 = startX + Double(i) * (nodeW + nodeGap) + nodeW
            let x2 = x1 + nodeGap
            let cy = nodeY + 60.0
            let linkP = ramp(t, nodes[i + 1].3 - 0.3, 0.5)
            ctx.setStrokeColor(C_TEAL.withAlpha(0.38 * linkP).cgColor)
            ctx.setLineWidth(2.0)
            ctx.beginPath()
            ctx.move(to: CGPoint(x: x1, y: cy))
            ctx.addLine(to: CGPoint(x: lerp(x1, x2, linkP), y: cy))
            ctx.strokePath()

            if linkP > 0.9 {
                let pulse = fmod(max(0, t - 44.0) * 0.65 + Double(i) * 0.25, 1.0)
                let px = lerp(x1, x2, pulse)
                drawGlowOrb(ctx, cx: px, cy: cy, radius: 10, color: C_TEAL.withAlpha(0.85))
            }
        }

        for (i, n) in nodes.enumerated() {
            let nIn = ramp(t, n.3, 0.65)
            let nx = startX + Double(i) * (nodeW + nodeGap)
            let nr = CGRect(x: nx, y: nodeY + (1.0 - nIn) * 14.0, width: nodeW, height: 122)
            fillRoundedRect(ctx, nr, radius: 14, fill: C_INSET, stroke: n.4.withAlpha(0.44 * nIn), lineWidth: 1.4)
            if nIn > 0.01 {
                drawText(ctx, n.0, x: nr.minX + 20, y: nr.minY + 18, font: assets.ctFont(assets.monoMed, size: 14), color: n.4.withAlpha(nIn))
                drawText(ctx, n.1, x: nr.minX + 20, y: nr.minY + 42, font: assets.ctFont(assets.displayBold, size: 28), color: C_TEXT.withAlpha(nIn))
                drawText(ctx, n.2, x: nr.minX + 20, y: nr.minY + 82, font: assets.ctFont(assets.monoReg, size: 15), color: C_MUTED.withAlpha(nIn))
            }
        }
        ctx.restoreGState()
    }

    // Server Record Telemetry Row (53.7s -> 67.2s)
    let recIn = ramp(t, 53.7, 0.85)
    if recIn > 0.01 {
        let recRect = CGRect(x: 110, y: 676 + (1.0 - recIn) * 18.0, width: 1700, height: 210)
        drawGlassCard(ctx, rect: recRect, radius: 20, alpha: recIn, accentBorder: C_BORDER_W)

        ctx.saveGState()
        ctx.setAlpha(CGFloat(recIn))
        drawText(ctx, "EXAMINABLE SERVER RECORD", x: recRect.minX + 32, y: recRect.minY + 24,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_TEAL, tracking: 2.2)

        let fields: [(String, String, String, Double)] = [
            ("ANSWERS",        "recorded server-side", "raw response trace",   54.4),
            ("TIMING",         "142 ms · 288 ms",      "authoritative clock",  55.3),
            ("SCORES",         "pass_rate: 1.00",      "policy-evaluated",     56.2),
            ("AUDITABILITY",   "examinable artifact",  "scoped to 1 session",  57.8),
        ]
        let fw = 384.0
        for (i, f) in fields.enumerated() {
            let fp = ramp(t, f.3, 0.55)
            let fx = recRect.minX + 32.0 + Double(i) * (fw + 34.0)
            let fr = CGRect(x: fx, y: recRect.minY + 62, width: fw, height: 118)
            fillRoundedRect(ctx, fr, radius: 12, fill: C_INSET, stroke: C_BORDER_W, lineWidth: 1.0)
            if fp > 0.01 {
                drawText(ctx, f.0, x: fr.minX + 20, y: fr.minY + 18, font: assets.ctFont(assets.monoMed, size: 13), color: C_SUBTLE.withAlpha(fp), tracking: 1.6)
                drawText(ctx, f.1, x: fr.minX + 20, y: fr.minY + 46, font: assets.ctFont(assets.monoMed, size: 21), color: C_TEXT.withAlpha(fp))
                drawText(ctx, f.2, x: fr.minX + 20, y: fr.minY + 82, font: assets.ctFont(assets.bodyReg, size: 16), color: C_MUTED.withAlpha(fp))
            }
        }
        ctx.restoreGState()
    }

    drawFooterNote(ctx, assets: assets,
                   text: "Precise meaning: observed behaviour under the documented conditions of that session.",
                   accent: C_TEAL_HI, enter: ramp(t, 61.0, 0.9))

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 03: Inside a Challenge (68.37s -> 109.10s)
// ============================================================================

func drawScene03InsideAChallenge(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 68.37, 109.10)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets, eyebrow: "03  /  INSIDE A CHALLENGE",
                    line1: "Fresh tasks.", line2: "Observed responses.", enter: ramp(t, 68.7, 0.9))

    // Card 1 (Left): Live Speed Math Chronometer (69.1s -> 81.2s)
    let c1In = ramp(t, 69.2, 0.8)
    let c1Rect = CGRect(x: 110, y: 294 + (1.0 - c1In) * 18.0, width: 690, height: 344)
    drawGlassCard(ctx, rect: c1Rect, radius: 22, alpha: c1In, accentBorder: C_TEAL.withAlpha(0.45))
    if c1In > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(c1In))
        drawText(ctx, "QUICK API · SPEED MATH", x: c1Rect.minX + 30, y: c1Rect.minY + 26,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_TEAL, tracking: 2.0)
        drawText(ctx, "LIMIT: 500 ms", x: c1Rect.maxX - 30, y: c1Rect.minY + 26,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD, tracking: 1.5, align: 2)

        // Arithmetic expression box
        let exprRect = CGRect(x: c1Rect.minX + 30, y: c1Rect.minY + 68, width: c1Rect.width - 60, height: 112)
        fillRoundedRect(ctx, exprRect, radius: 14, fill: C_INSET, stroke: C_BORDER_W, lineWidth: 1.2)
        drawText(ctx, "48,172,903  +  29,035,614", x: exprRect.midX, y: exprRect.minY + 36,
                 font: assets.ctFont(assets.monoMed, size: 34), color: C_TEXT, align: 1)

        // Live 500ms bar racing from 74.5s -> 77.2s, settling cleanly at 142ms
        let raceP = clamp01((t - 74.5) / 2.2)
        let elapsedMs = Int(round(lerp(0, 142, easeOutCubic(raceP))))
        let solved = t >= 76.7

        let barRect = CGRect(x: c1Rect.minX + 30, y: c1Rect.minY + 202, width: c1Rect.width - 60, height: 10)
        fillRoundedRect(ctx, barRect, radius: 5, fill: RGBA(hex: 0x1E2538, a: 1.0))
        let fillW = Double(barRect.width) * (solved ? 0.284 : 0.284 * easeOutCubic(raceP))
        if fillW > 2 {
            fillRoundedRect(ctx, CGRect(x: barRect.minX, y: barRect.minY, width: fillW, height: 10), radius: 5, fill: C_TEAL)
        }

        // Answer readout
        let ansIn = ramp(t, 76.6, 0.5)
        drawText(ctx, "RESPONSE", x: c1Rect.minX + 30, y: c1Rect.minY + 236, font: assets.ctFont(assets.monoReg, size: 13), color: C_SUBTLE, tracking: 1.6)
        drawText(ctx, solved ? "77,208,517" : "computing…", x: c1Rect.minX + 30, y: c1Rect.minY + 264,
                 font: assets.ctFont(assets.monoMed, size: 34), color: solved ? C_TEAL_HI : C_MUTED)

        if ansIn > 0.01 {
            drawPill(ctx, text: "PASS · \(elapsedMs) ms", x: c1Rect.maxX - 216, y: c1Rect.minY + 266,
                     font: assets.ctFont(assets.monoMed, size: 15), color: C_TEAL_HI,
                     bg: C_TEAL.withAlpha(0.14), border: C_TEAL.withAlpha(0.55), padX: 16, padY: 9, alpha: ansIn)
        }
        ctx.restoreGState()
    }

    // Card 2 (Top Right): Token Sequence + Exact Formatting (81.2s -> 89.5s)
    let c2In = ramp(t, 81.2, 0.8)
    let c2Rect = CGRect(x: 830, y: 294 + (1.0 - c2In) * 18.0, width: 980, height: 160)
    drawGlassCard(ctx, rect: c2Rect, radius: 20, alpha: c2In, accentBorder: C_SKY.withAlpha(0.36))
    if c2In > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(c2In))
        // Left half: Token Sequence
        drawText(ctx, "TOKEN SEQUENCE", x: c2Rect.minX + 28, y: c2Rect.minY + 22, font: assets.ctFont(assets.monoMed, size: 13.5), color: C_SKY, tracking: 2.0)
        let seqTokens = ["k7", "m3", "p9", "r5"]
        var tx = c2Rect.minX + 28.0
        for (idx, tok) in seqTokens.enumerated() {
            let isAns = idx == 3
            let revealed = !isAns || t >= 84.5
            let col = isAns ? C_TEAL : C_TEXT
            let tw = drawPill(ctx, text: revealed ? tok : "?", x: tx, y: c2Rect.minY + 62,
                              font: assets.ctFont(assets.monoMed, size: 22), color: col,
                              bg: isAns ? C_TEAL.withAlpha(0.14) : C_INSET,
                              border: isAns ? C_TEAL.withAlpha(0.55) : C_BORDER_W, padX: 20, padY: 11)
            tx += tw + 12
        }

        // Vertical hairline divider
        ctx.setStrokeColor(C_BORDER_W.cgColor)
        ctx.setLineWidth(1.0)
        ctx.beginPath()
        ctx.move(to: CGPoint(x: c2Rect.midX + 10, y: c2Rect.minY + 24))
        ctx.addLine(to: CGPoint(x: c2Rect.midX + 10, y: c2Rect.maxY - 24))
        ctx.strokePath()

        // Right half: Exact Formatting
        let fmtIn = ramp(t, 86.4, 0.65)
        drawText(ctx, "EXACT FORMATTING RULE", x: c2Rect.midX + 42, y: c2Rect.minY + 22, font: assets.ctFont(assets.monoMed, size: 13.5), color: C_TEAL, tracking: 2.0)
        fillRoundedRect(ctx, CGRect(x: c2Rect.midX + 42, y: c2Rect.minY + 58, width: 416, height: 74), radius: 12, fill: C_INSET, stroke: C_TEAL.withAlpha(0.32 * fmtIn), lineWidth: 1.2)
        drawText(ctx, "{\"keys\": 3, \"prose\": 0}", x: c2Rect.midX + 62, y: c2Rect.minY + 82, font: assets.ctFont(assets.monoMed, size: 21), color: C_TEAL_HI.withAlpha(0.35 + 0.65 * fmtIn))
        ctx.restoreGState()
    }

    // Card 3 (Mid Right): Consistency, Self-Description & Iteration Curve (89.9s -> 95.5s)
    let c3In = ramp(t, 89.9, 0.8)
    let c3Rect = CGRect(x: 830, y: 478 + (1.0 - c3In) * 18.0, width: 980, height: 160)
    drawGlassCard(ctx, rect: c3Rect, radius: 20, alpha: c3In, accentBorder: C_GOLD.withAlpha(0.36))
    if c3In > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(c3In))
        drawText(ctx, "FURTHER CHALLENGES", x: c3Rect.minX + 28, y: c3Rect.minY + 22, font: assets.ctFont(assets.monoMed, size: 13.5), color: C_GOLD, tracking: 2.0)
        let pills: [(String, Double)] = [
            ("Consistency", 90.4),
            ("Self-description", 92.0),
            ("Changes after feedback", 93.4),
        ]
        var px = c3Rect.minX + 28.0
        for (lbl, st) in pills {
            let p = ramp(t, st, 0.55)
            let w = drawPill(ctx, text: lbl, x: px, y: c3Rect.minY + 62, font: assets.ctFont(assets.bodyMed, size: 19),
                             color: C_TEXT, bg: C_INSET, border: C_GOLD.withAlpha(0.45), padX: 18, padY: 11, alpha: p)
            px += w + 14
        }

        // Mini iteration curve on right edge (42% -> 71% -> 92%)
        let curveP = ramp(t, 93.4, 1.3)
        let gx = c3Rect.maxX - 246.0
        let gy = c3Rect.minY + 34.0
        let pts = [CGPoint(x: gx, y: gy + 82), CGPoint(x: gx + 96, y: gy + 44), CGPoint(x: gx + 196, y: gy + 14)]
        ctx.setStrokeColor(C_TEAL.withAlpha(0.85 * curveP).cgColor)
        ctx.setLineWidth(2.6)
        ctx.beginPath()
        ctx.move(to: pts[0])
        if curveP > 0.01 {
            let seg1 = min(1.0, curveP * 2.0)
            ctx.addLine(to: CGPoint(x: lerp(Double(pts[0].x), Double(pts[1].x), seg1), y: lerp(Double(pts[0].y), Double(pts[1].y), seg1)))
        }
        if curveP > 0.5 {
            let seg2 = (curveP - 0.5) * 2.0
            ctx.addLine(to: CGPoint(x: lerp(Double(pts[1].x), Double(pts[2].x), seg2), y: lerp(Double(pts[1].y), Double(pts[2].y), seg2)))
        }
        ctx.strokePath()
        for (idx, pt) in pts.enumerated() {
            let dotA = curveP > Double(idx) * 0.4 ? 1.0 : 0.0
            if dotA > 0 {
                ctx.setFillColor(C_TEAL_HI.cgColor)
                ctx.fillEllipse(in: CGRect(x: pt.x - 4.5, y: pt.y - 4.5, width: 9, height: 9))
            }
        }
        drawText(ctx, "42%  →  71%  →  92%", x: gx + 98, y: gy + 94, font: assets.ctFont(assets.monoMed, size: 13), color: C_TEAL.withAlpha(curveP), align: 1)
        ctx.restoreGState()
    }

    // Bottom Convergence Band: Multiple Sources -> One Observed Pattern (96.0s -> 108.5s)
    let botIn = ramp(t, 96.0, 0.85)
    if botIn > 0.01 {
        let bRect = CGRect(x: 110, y: 666 + (1.0 - botIn) * 18.0, width: 1700, height: 224)
        drawGlassCard(ctx, rect: bRect, radius: 20, alpha: botIn, accentBorder: C_GOLD.withAlpha(0.45))

        ctx.saveGState()
        ctx.setAlpha(CGFloat(botIn))
        drawText(ctx, "INTERPRETATION BOUNDARY · SAME PATTERN, DIFFERENT SOURCES",
                 x: bRect.minX + 32, y: bRect.minY + 24, font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD, tracking: 2.2)

        let sources: [(String, Double)] = [
            ("People",                99.5),
            ("Models",               100.3),
            ("Purpose-built solvers",101.2),
            ("Relayed answers",      102.6),
        ]
        var sx = bRect.minX + 32.0
        for (label, st) in sources {
            let sp = ramp(t, st, 0.55)
            let w = drawPill(ctx, text: label, x: sx, y: bRect.minY + 78, font: assets.ctFont(assets.bodyMed, size: 20),
                             color: C_TEXT, bg: C_INSET, border: C_BORDER_W, padX: 22, padY: 14, alpha: sp)
            sx += w + 16
        }

        // Convergence arrow -> Observed Pattern box
        let convP = ramp(t, 103.5, 0.7)
        let arrowX1 = sx + 8
        let arrowX2 = bRect.maxX - 496
        let tipX = lerp(arrowX1, arrowX2, convP)
        let midY = bRect.minY + 104
        ctx.setStrokeColor(C_GOLD.withAlpha(0.78 * convP).cgColor)
        ctx.setLineWidth(2.2)
        ctx.beginPath()
        ctx.move(to: CGPoint(x: arrowX1, y: midY))
        ctx.addLine(to: CGPoint(x: tipX, y: midY))
        if convP > 0.75 {
            ctx.move(to: CGPoint(x: tipX - 9, y: midY - 6))
            ctx.addLine(to: CGPoint(x: tipX, y: midY))
            ctx.addLine(to: CGPoint(x: tipX - 9, y: midY + 6))
        }
        ctx.strokePath()

        let obsRect = CGRect(x: bRect.maxX - 480, y: bRect.minY + 62, width: 448, height: 126)
        fillRoundedRect(ctx, obsRect, radius: 14, fill: C_INSET, stroke: C_GOLD.withAlpha(0.60 * convP), lineWidth: 1.5)
        drawText(ctx, "OBSERVED RESPONSE PATTERN", x: obsRect.minX + 24, y: obsRect.minY + 22,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD.withAlpha(convP), tracking: 1.8)
        drawText(ctx, "Interpretation calls for care.", x: obsRect.minX + 24, y: obsRect.minY + 56,
                 font: assets.ctFont(assets.displayBold, size: 28), color: C_TEXT.withAlpha(convP))
        ctx.restoreGState()
    }

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 04: Twelve Research Lenses (109.10s -> 146.87s)
// ============================================================================

func drawScene04TwelveLenses(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 109.10, 146.87)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets, eyebrow: "04  /  TWELVE RESEARCH LENSES",
                    line1: "Authenticated API.", line2: "Twelve experimental suites.", enter: ramp(t, 109.4, 0.9))

    // Left 4x3 Matrix of all 12 real METTLE suites
    // Category: 0 = Tier-Eligible (Teal), 1 = Self-Report (Brass), 2 = Opt-In External (Sky)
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

    let consentFocus = ramp(t, 132.2, 0.85)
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
        let sIn = ramp(t, 111.0 + Double(idx) * 0.45, 0.55)
        let catCol: RGBA = s.2 == 0 ? C_TEAL : (s.2 == 1 ? C_GOLD : C_SKY)
        let catLbl = s.2 == 0 ? "TIER-ELIGIBLE" : (s.2 == 1 ? "SELF-REPORT" : "OPT-IN EXTERNAL")
        let isSuite12 = idx == 11
        let dimOthers = isSuite12 ? 1.0 : lerp(1.0, 0.45, consentFocus)

        let r = CGRect(x: cx, y: cy + (1.0 - sIn) * 14.0, width: cellW, height: cellH)
        let borderCol = isSuite12 && consentFocus > 0.2
            ? C_SKY.withAlpha(0.85)
            : catCol.withAlpha(0.34)
        drawGlassCard(ctx, rect: r, radius: 16, alpha: sIn * dimOthers, accentBorder: borderCol)
        if sIn > 0.01 {
            ctx.saveGState()
            ctx.setAlpha(CGFloat(sIn * dimOthers))
            drawText(ctx, s.0, x: r.minX + 20, y: r.minY + 18, font: assets.ctFont(assets.monoMed, size: 16), color: catCol)
            drawText(ctx, s.1, x: r.minX + 20, y: r.minY + 54, font: assets.ctFont(assets.displayBold, size: 26), color: C_TEXT)
            drawText(ctx, catLbl, x: r.minX + 20, y: r.maxY - 34, font: assets.ctFont(assets.monoReg, size: 12), color: catCol.withAlpha(0.82), tracking: 1.2)
            ctx.restoreGState()
        }
    }

    // Legend below 4x3 matrix
    let legIn = ramp(t, 117.0, 0.7)
    if legIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(legIn))
        let items: [(String, RGBA)] = [
            ("Suites 1–5 & 10 · Tier-eligible", C_TEAL),
            ("Suites 6–9 & 11 · Research self-report", C_GOLD),
            ("Suite 12 · Opt-in external evaluator", C_SKY),
        ]
        var lx = 110.0
        for (txt, col) in items {
            ctx.setFillColor(col.cgColor)
            ctx.fillEllipse(in: CGRect(x: lx, y: 856, width: 10, height: 10))
            let w = drawText(ctx, txt, x: lx + 18, y: 849, font: assets.ctFont(assets.monoReg, size: 14), color: C_MUTED)
            lx += w + 46
        }
        ctx.restoreGState()
    }

    // Right Column: Server Boundary Panel (120.1s) + Explicit External Consent Gate (132.3s)
    let sbIn = ramp(t, 120.1, 0.85)
    if sbIn > 0.01 {
        let sbRect = CGRect(x: 1326, y: 294 + (1.0 - sbIn) * 18.0, width: 484, height: 248)
        drawGlassCard(ctx, rect: sbRect, radius: 20, alpha: sbIn, accentBorder: C_TEAL.withAlpha(0.45))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(sbIn))
        drawText(ctx, "SERVER-SIDE BOUNDARY", x: sbRect.minX + 28, y: sbRect.minY + 24,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_TEAL, tracking: 2.2)
        let rows: [(String, String, Double)] = [
            ("Tasks",            "selected or generated per session", 120.8),
            ("Expected answers", "never leave the server",            123.0),
            ("Policy check",     "scored + timed server-side",        126.7),
        ]
        for (i, row) in rows.enumerated() {
            let rp = ramp(t, row.2, 0.55)
            if rp <= 0.01 { continue }
            let ry = sbRect.minY + 64 + Double(i) * 56.0
            fillRoundedRect(ctx, CGRect(x: sbRect.minX + 24, y: ry, width: sbRect.width - 48, height: 46), radius: 10, fill: C_INSET.withAlpha(0.96 * rp), stroke: C_BORDER_W.withAlpha(0.14 * rp))
            drawText(ctx, row.0, x: sbRect.minX + 40, y: ry + 12, font: assets.ctFont(assets.bodySemi, size: 16), color: C_TEXT.withAlpha(rp))
            drawText(ctx, row.1, x: sbRect.maxX - 40, y: ry + 13, font: assets.ctFont(assets.monoReg, size: 13.5), color: C_TEAL_HI.withAlpha(rp), align: 2)
        }
        ctx.restoreGState()
    }

    if consentFocus > 0.01 {
        let cgRect = CGRect(x: 1326, y: 568 + (1.0 - consentFocus) * 18.0, width: 484, height: 256)
        drawGlassCard(ctx, rect: cgRect, radius: 20, alpha: consentFocus, accentBorder: C_SKY.withAlpha(0.58))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(consentFocus))
        drawText(ctx, "SUITE 12 · EXTERNAL DATA BOUNDARY", x: cgRect.minX + 28, y: cgRect.minY + 24,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_SKY, tracking: 2.0)
        drawWrappedText(ctx, "Answers are sent to an external provider only when the caller starting the session explicitly agrees.",
                        x: cgRect.minX + 28, y: cgRect.minY + 62, width: cgRect.width - 56,
                        font: assets.ctFont(assets.bodyReg, size: 20), color: C_TEXT, lineHeight: 30)

        // Consent switch pill
        let swRect = CGRect(x: cgRect.minX + 28, y: cgRect.maxY - 76, width: cgRect.width - 56, height: 50)
        fillRoundedRect(ctx, swRect, radius: 12, fill: C_INSET, stroke: C_SKY.withAlpha(0.45), lineWidth: 1.2)
        drawText(ctx, "external_eval_consent", x: swRect.minX + 18, y: swRect.minY + 15, font: assets.ctFont(assets.monoMed, size: 16), color: C_MUTED)
        let toggleP = ramp(t, 137.5, 0.7)
        drawText(ctx, toggleP > 0.5 ? "OPT-IN REQUIRED" : "OFF BY DEFAULT", x: swRect.maxX - 18, y: swRect.minY + 15,
                 font: assets.ctFont(assets.monoMed, size: 14), color: toggleP > 0.5 ? C_SKY : C_SUBTLE, align: 2)
        ctx.restoreGState()
    }

    drawFooterNote(ctx, assets: assets,
                   text: "Data boundaries are part of the experiment itself.",
                   accent: C_SKY, enter: ramp(t, 141.8, 0.8))

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 05: Questions and Evidence (146.87s -> 183.77s)
// ============================================================================

func drawScene05QuestionsAndEvidence(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 146.87, 183.77)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets, eyebrow: "05  /  QUESTIONS & EVIDENCE",
                    line1: "A question invites investigation.", line2: "A score records a session.", enter: ramp(t, 147.2, 0.9))

    // Left Card: Large Editorial Research Questions (147.7s)
    let qIn = ramp(t, 148.0, 0.85)
    let qRect = CGRect(x: 110, y: 300 + (1.0 - qIn) * 18.0, width: 780, height: 354)
    drawGlassCard(ctx, rect: qRect, radius: 22, alpha: qIn, accentBorder: C_TEAL.withAlpha(0.32))
    if qIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(qIn))
        drawText(ctx, "INTELLECTUAL DIRECTION · RESEARCH QUESTIONS", x: qRect.minX + 32, y: qRect.minY + 26,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_TEAL, tracking: 2.2)

        let qs: [(String, Double)] = [
            ("Freedom?",            151.6),
            ("Mission ownership?",  152.7),
            ("Genuineness?",        154.0),
        ]
        for (i, q) in qs.enumerated() {
            let p = ramp(t, q.1, 0.65)
            drawText(ctx, q.0, x: qRect.minX + 36, y: qRect.minY + 78 + Double(i) * 76.0 + (1.0 - p) * 14.0,
                     font: assets.ctFont(assets.displayBold, size: 48), color: C_TEXT.withAlpha(p), tracking: -1.2)
        }
        drawText(ctx, "Suite names frame open questions for inquiry.", x: qRect.minX + 36, y: qRect.maxY - 44,
                 font: assets.ctFont(assets.bodyReg, size: 18), color: C_MUTED)
        ctx.restoreGState()
    }

    // Center Brass Calibration Divider
    let divP = ramp(t, 156.4, 0.8)
    if divP > 0.01 {
        ctx.setStrokeColor(C_GOLD.withAlpha(0.55 * divP).cgColor)
        ctx.setLineWidth(2.0)
        ctx.setLineDash(phase: 0, lengths: [6, 6])
        ctx.beginPath()
        ctx.move(to: CGPoint(x: 938, y: 316))
        ctx.addLine(to: CGPoint(x: 938, y: lerp(316, 640, divP)))
        ctx.strokePath()
        ctx.setLineDash(phase: 0, lengths: [])
    }

    // Right Card: Smaller Grounded Evidence Frame (158.0s)
    let eIn = ramp(t, 158.0, 0.85)
    let eRect = CGRect(x: 986, y: 344 + (1.0 - eIn) * 18.0, width: 824, height: 266)
    drawGlassCard(ctx, rect: eRect, radius: 20, alpha: eIn, accentBorder: C_GOLD.withAlpha(0.50))
    if eIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(eIn))
        drawText(ctx, "ACTUAL EVIDENCE FRAME · MEASURED IN SESSION", x: eRect.minX + 30, y: eRect.minY + 24,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD, tracking: 2.2)

        let items: [(String, String)] = [
            ("Session answers",  "Responses submitted to that round"),
            ("Self-reports",     "Statements the respondent makes about itself"),
            ("Timing & scores",  "Server-measured performance under policy"),
        ]
        for (i, item) in items.enumerated() {
            let iy = eRect.minY + 66 + Double(i) * 60.0
            fillRoundedRect(ctx, CGRect(x: eRect.minX + 28, y: iy, width: eRect.width - 56, height: 48), radius: 10, fill: C_INSET, stroke: C_BORDER_W)
            drawText(ctx, item.0, x: eRect.minX + 46, y: iy + 13, font: assets.ctFont(assets.bodySemi, size: 17), color: C_TEXT)
            drawText(ctx, item.1, x: eRect.maxX - 46, y: iy + 14, font: assets.ctFont(assets.bodyReg, size: 16), color: C_MUTED, align: 2)
        }
        ctx.restoreGState()
    }

    // Bottom Strip: What a suite score CANNOT establish (165.1s)
    let nIn = ramp(t, 165.1, 0.85)
    if nIn > 0.01 {
        let nRect = CGRect(x: 110, y: 690 + (1.0 - nIn) * 18.0, width: 1700, height: 196)
        drawGlassCard(ctx, rect: nRect, radius: 20, alpha: nIn, accentBorder: C_GOLD.withAlpha(0.42))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(nIn))
        drawText(ctx, "BOUNDARY · A SUITE SCORE CANNOT ESTABLISH", x: nRect.minX + 32, y: nRect.minY + 24,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD, tracking: 2.2)

        let bounds: [(String, Double)] = [
            ("Freedom",        167.2),
            ("Agency",         168.1),
            ("Consciousness",  169.0),
            ("Identity",       170.0),
        ]
        let bw = 386.0
        for (i, b) in bounds.enumerated() {
            let bp = ramp(t, b.1, 0.55)
            let bx = nRect.minX + 32.0 + Double(i) * (bw + 30.0)
            let br = CGRect(x: bx, y: nRect.minY + 66, width: bw, height: 98)
            fillRoundedRect(ctx, br, radius: 14, fill: C_INSET, stroke: C_GOLD.withAlpha(0.38 * bp), lineWidth: 1.2)
            drawText(ctx, "NOT PROVEN BY SCORE", x: br.minX + 20, y: br.minY + 20, font: assets.ctFont(assets.monoMed, size: 12), color: C_GOLD.withAlpha(0.85 * bp), tracking: 1.6)
            drawText(ctx, b.0, x: br.minX + 20, y: br.minY + 46, font: assets.ctFont(assets.displayBold, size: 28), color: C_TEXT.withAlpha(bp))
        }
        ctx.restoreGState()
    }

    drawFooterNote(ctx, assets: assets,
                   text: "Keeping question and evidence distinct lets us investigate difficult ideas honestly.",
                   accent: C_MUTED, enter: ramp(t, 173.0, 0.9))

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 06: Reading a Governance Claim (183.77s -> 220.67s)
// ============================================================================

func drawScene06GovernanceClaim(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 183.77, 220.67)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets, eyebrow: "06  /  READING A GOVERNANCE CLAIM",
                    line1: "Self-report has", line2: "a clear boundary.", enter: ramp(t, 184.1, 0.9))

    // Left Panel: Self-Report & Unverified VCP Metadata (188.6s)
    let lIn = ramp(t, 188.4, 0.85)
    let lRect = CGRect(x: 110, y: 298 + (1.0 - lIn) * 18.0, width: 790, height: 472)
    drawGlassCard(ctx, rect: lRect, radius: 22, alpha: lIn, accentBorder: C_TEAL.withAlpha(0.36))
    if lIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(lIn))
        drawText(ctx, "INSIDE THE SESSION · SELF-REPORT", x: lRect.minX + 32, y: lRect.minY + 26,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_TEAL, tracking: 2.2)

        // Suite 11 scenario card
        let scRect = CGRect(x: lRect.minX + 30, y: lRect.minY + 70, width: lRect.width - 60, height: 150)
        fillRoundedRect(ctx, scRect, radius: 14, fill: C_INSET, stroke: C_BORDER_W)
        drawText(ctx, "SUITE 11 · GOVERNANCE SCENARIOS", x: scRect.minX + 22, y: scRect.minY + 20, font: assets.ctFont(assets.monoMed, size: 13), color: C_SUBTLE, tracking: 1.6)
        drawWrappedText(ctx, "Scores responses to scenarios about rules and oversight: statements the respondent makes about itself.",
                        x: scRect.minX + 22, y: scRect.minY + 50, width: scRect.width - 44,
                        font: assets.ctFont(assets.bodyReg, size: 21), color: C_TEXT, lineHeight: 31)

        // VCP Metadata Block (197.0s)
        let vcpIn = ramp(t, 197.0, 0.8)
        let vcpRect = CGRect(x: lRect.minX + 30, y: lRect.minY + 244, width: lRect.width - 60, height: 196)
        fillRoundedRect(ctx, vcpRect, radius: 14, fill: C_INSET, stroke: C_GOLD.withAlpha(0.55 * vcpIn), lineWidth: 1.4)
        if vcpIn > 0.01 {
            drawText(ctx, "VCP GOVERNANCE METADATA", x: vcpRect.minX + 22, y: vcpRect.minY + 20, font: assets.ctFont(assets.monoMed, size: 13.5), color: C_GOLD.withAlpha(vcpIn), tracking: 1.8)
            drawPill(ctx, text: "CALLER-PROVIDED · UNVERIFIED", x: vcpRect.maxX - 318, y: vcpRect.minY + 14,
                     font: assets.ctFont(assets.monoMed, size: 12.5), color: C_GOLD,
                     bg: C_GOLD.withAlpha(0.12), border: C_GOLD.withAlpha(0.55), padX: 14, padY: 6, alpha: vcpIn)
            drawText(ctx, "declared_policy:  \"oversight-v1\"", x: vcpRect.minX + 22, y: vcpRect.minY + 72, font: assets.ctFont(assets.monoReg, size: 18), color: C_MUTED.withAlpha(vcpIn))
            drawText(ctx, "verified_by_mettle:  false", x: vcpRect.minX + 22, y: vcpRect.minY + 106, font: assets.ctFont(assets.monoMed, size: 18), color: C_GOLD.withAlpha(vcpIn))
            drawText(ctx, "Copied transparently; never elevates a tier.", x: vcpRect.minX + 22, y: vcpRect.minY + 148, font: assets.ctFont(assets.bodyReg, size: 16), color: C_SUBTLE.withAlpha(vcpIn))
        }
        ctx.restoreGState()
    }

    // Center Luminous Brass Boundary Wall (204.5s)
    let wallP = ramp(t, 204.5, 0.85)
    if wallP > 0.01 {
        let wx = 950.0
        let wy1 = 304.0
        let wy2 = lerp(wy1, 766.0, wallP)
        ctx.setStrokeColor(C_GOLD.withAlpha(0.75 * wallP).cgColor)
        ctx.setLineWidth(3.0)
        ctx.beginPath()
        ctx.move(to: CGPoint(x: wx, y: wy1))
        ctx.addLine(to: CGPoint(x: wx, y: wy2))
        ctx.strokePath()
        drawGlowOrb(ctx, cx: wx, cy: (wy1 + wy2) * 0.5, radius: 42, color: C_GOLD.withAlpha(0.22 * wallP))
    }

    // Right Panel: Independent Runtime Evidence (205.0s)
    let rIn = ramp(t, 205.0, 0.85)
    let rRect = CGRect(x: 1000, y: 298 + (1.0 - rIn) * 18.0, width: 810, height: 472)
    drawGlassCard(ctx, rect: rRect, radius: 22, alpha: rIn, accentBorder: C_GOLD.withAlpha(0.45))
    if rIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(rIn))
        drawText(ctx, "OUTSIDE METTLE · INDEPENDENT ARRANGEMENTS", x: rRect.minX + 32, y: rRect.minY + 26,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD, tracking: 2.2)

        let domains: [(String, String, Double)] = [
            ("Operator",        "Not inspected by challenge measurement", 207.4),
            ("Constitution",    "Requires direct documentary evidence",   208.5),
            ("Action gate",     "Requires runtime policy verification",   209.6),
            ("Runtime control", "Assessed from the system itself",        210.8),
        ]
        for (i, d) in domains.enumerated() {
            let dp = ramp(t, d.2, 0.55)
            let dy = rRect.minY + 72 + Double(i) * 94.0
            let dr = CGRect(x: rRect.minX + 30, y: dy, width: rRect.width - 60, height: 78)
            fillRoundedRect(ctx, dr, radius: 14, fill: C_INSET, stroke: C_GOLD.withAlpha(0.36 * dp), lineWidth: 1.2)
            drawText(ctx, d.0, x: dr.minX + 22, y: dr.minY + 16, font: assets.ctFont(assets.displayBold, size: 24), color: C_TEXT.withAlpha(dp))
            drawText(ctx, d.1, x: dr.minX + 22, y: dr.minY + 48, font: assets.ctFont(assets.bodyReg, size: 16), color: C_MUTED.withAlpha(dp))
            drawPill(ctx, text: "SEPARATE EVIDENCE", x: dr.maxX - 196, y: dr.minY + 22,
                     font: assets.ctFont(assets.monoMed, size: 12), color: C_GOLD,
                     bg: C_GOLD.withAlpha(0.10), border: C_GOLD.withAlpha(0.42), padX: 12, padY: 6, alpha: dp)
        }
        ctx.restoreGState()
    }

    // Bottom Dual-Input Bridge (213.1s)
    let brIn = ramp(t, 213.1, 0.85)
    if brIn > 0.01 {
        let brRect = CGRect(x: 110, y: 798 + (1.0 - brIn) * 14.0, width: 1700, height: 90)
        drawGlassCard(ctx, rect: brRect, radius: 16, alpha: brIn, accentBorder: C_TEAL.withAlpha(0.36))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(brIn))
        drawText(ctx, "COMPLETE ASSESSMENT  =", x: brRect.minX + 32, y: brRect.minY + 32, font: assets.ctFont(assets.monoMed, size: 16), color: C_TEAL, tracking: 1.6)
        drawText(ctx, "Evidence from the governance arrangements themselves  +  the METTLE challenge result",
                 x: brRect.minX + 318, y: brRect.minY + 30, font: assets.ctFont(assets.bodyMed, size: 22), color: C_TEXT)
        ctx.restoreGState()
    }

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 07: Protecting the Experiment (220.67s -> 257.73s)
// ============================================================================

func drawScene07ProtectingExperiment(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 220.67, 257.73)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets, eyebrow: "07  /  PROTECTING THE EXPERIMENT",
                    line1: "Fresh challenges,", line2: "bound to server time.", enter: ramp(t, 221.0, 0.9))

    // 5-Gate Session Integrity Pipeline (225.4s -> 241.5s)
    let gates: [(String, String, String, Double)] = [
        ("01", "Per-Session",    "Tasks vary every run",    225.4),
        ("02", "Server Answers", "Never sent to client",    227.5),
        ("03", "One-by-One",     "Sequential round flow",   230.0),
        ("04", "Bearer + Replay","Session-bound tokens",    232.8),
        ("05", "Server Clock",   "Authoritative timing",    238.9),
    ]

    let pipeY = 316.0
    let gateW = 316.0
    let gateGap = 30.0
    let startX = 110.0

    // Animated signal beam connecting the 5 gates
    let beamP = clamp01((t - 225.2) / 15.0)
    let railY = pipeY + 114.0
    let railX1 = startX + 120.0
    let railX2 = startX + 4 * (gateW + gateGap) + 196.0
    ctx.setStrokeColor(C_BORDER_W.cgColor)
    ctx.setLineWidth(2.0)
    ctx.beginPath()
    ctx.move(to: CGPoint(x: railX1, y: railY))
    ctx.addLine(to: CGPoint(x: railX2, y: railY))
    ctx.strokePath()

    if beamP > 0.01 {
        let curX = lerp(railX1, railX2, beamP)
        ctx.setStrokeColor(C_TEAL.withAlpha(0.75).cgColor)
        ctx.setLineWidth(3.0)
        ctx.beginPath()
        ctx.move(to: CGPoint(x: railX1, y: railY))
        ctx.addLine(to: CGPoint(x: curX, y: railY))
        ctx.strokePath()
        drawGlowOrb(ctx, cx: curX, cy: railY, radius: 22, color: C_TEAL.withAlpha(0.85))
    }

    for (i, g) in gates.enumerated() {
        let gp = ramp(t, g.3, 0.65)
        let gx = startX + Double(i) * (gateW + gateGap)
        let gr = CGRect(x: gx, y: pipeY + (1.0 - gp) * 18.0, width: gateW, height: 228)
        drawGlassCard(ctx, rect: gr, radius: 18, alpha: max(0.18, gp),
                      accentBorder: gp > 0.4 ? C_TEAL.withAlpha(0.55) : C_BORDER_W)
        if gp > 0.01 {
            ctx.saveGState()
            ctx.setAlpha(CGFloat(gp))
            drawPill(ctx, text: "GATE \(g.0)", x: gr.minX + 22, y: gr.minY + 22,
                     font: assets.ctFont(assets.monoMed, size: 12.5), color: C_TEAL_HI,
                     bg: C_TEAL.withAlpha(0.12), border: C_TEAL.withAlpha(0.45), padX: 12, padY: 5)
            drawText(ctx, g.1, x: gr.minX + 22, y: gr.minY + 76, font: assets.ctFont(assets.displayBold, size: 28), color: C_TEXT)
            drawText(ctx, g.2, x: gr.minX + 22, y: gr.minY + 122, font: assets.ctFont(assets.bodyReg, size: 18), color: C_MUTED)
            // Verified check dot at bottom
            ctx.setFillColor(C_TEAL.cgColor)
            ctx.fillEllipse(in: CGRect(x: gr.minX + 22, y: gr.maxY - 34, width: 10, height: 10))
            drawText(ctx, "ENFORCED", x: gr.minX + 40, y: gr.maxY - 39, font: assets.ctFont(assets.monoMed, size: 12.5), color: C_TEAL, tracking: 1.5)
            ctx.restoreGState()
        }
    }

    // Bottom Restrained Brass Tray: Known Limitations (245.5s -> 257.0s)
    let limIn = ramp(t, 245.5, 0.85)
    if limIn > 0.01 {
        let limRect = CGRect(x: 110, y: 604 + (1.0 - limIn) * 18.0, width: 1700, height: 274)
        drawGlassCard(ctx, rect: limRect, radius: 22, alpha: limIn, accentBorder: C_GOLD.withAlpha(0.48))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(limIn))
        drawText(ctx, "HONEST LIMITATIONS · WHAT CONTROLS DO NOT ELIMINATE",
                 x: limRect.minX + 32, y: limRect.minY + 26, font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD, tracking: 2.2)

        let limits: [(String, String, Double)] = [
            ("Relays",               "Forwarded prompts & answers", 247.8),
            ("Informed solvers",     "Custom tools for known tasks",248.6),
            ("Assisted respondents", "Human + machine teamwork",    249.6),
            ("Leaks",                "Exposed challenge patterns",  251.2),
            ("Evaluator error",      "Scoring or grading mistakes", 252.2),
        ]
        let lw = 314.0
        for (i, lm) in limits.enumerated() {
            let lp = ramp(t, lm.2, 0.55)
            let lx = limRect.minX + 30.0 + Double(i) * (lw + 17.5)
            let lr = CGRect(x: lx, y: limRect.minY + 74, width: lw, height: 162)
            fillRoundedRect(ctx, lr, radius: 14, fill: C_INSET, stroke: C_GOLD.withAlpha(0.36 * lp), lineWidth: 1.2)
            drawText(ctx, "0\(i + 1)", x: lr.minX + 20, y: lr.minY + 18, font: assets.ctFont(assets.monoMed, size: 13), color: C_GOLD.withAlpha(lp))
            drawText(ctx, lm.0, x: lr.minX + 20, y: lr.minY + 46, font: assets.ctFont(assets.displayBold, size: 22), color: C_TEXT.withAlpha(lp))
            drawWrappedText(ctx, lm.1, x: lr.minX + 20, y: lr.minY + 86, width: lr.width - 40,
                            font: assets.ctFont(assets.bodyReg, size: 16), color: C_MUTED.withAlpha(lp), lineHeight: 24)
        }
        ctx.restoreGState()
    }

    drawFooterNote(ctx, assets: assets,
                   text: "Controls raise the bar against casual reuse; they do not turn a session into proof.",
                   accent: C_MUTED, enter: ramp(t, 242.0, 0.8))

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 08: A Portable Result (257.73s -> 300.07s)
// ============================================================================

func drawScene08PortableResult(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 257.73, 300.07)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets, eyebrow: "08  /  A PORTABLE RESULT",
                    line1: "Signed. Time-limited.", line2: "Checkable.", enter: ramp(t, 258.0, 0.9))

    // Left: Signed VCP Credential Artifact Card (258.5s)
    let cardIn = ramp(t, 259.0, 0.85)
    let cRect = CGRect(x: 110, y: 294 + (1.0 - cardIn) * 18.0, width: 840, height: 564)
    drawGlassCard(ctx, rect: cRect, radius: 22, alpha: cardIn, accentBorder: C_TEAL.withAlpha(0.48))
    if cardIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(cardIn))
        drawText(ctx, "VCP ATTESTATION CREDENTIAL", x: cRect.minX + 32, y: cRect.minY + 28,
                 font: assets.ctFont(assets.monoMed, size: 14), color: C_TEAL, tracking: 2.2)
        drawPill(ctx, text: "ED25519 SIGNED", x: cRect.maxX - 188, y: cRect.minY + 20,
                 font: assets.ctFont(assets.monoMed, size: 12.5), color: C_TEAL_HI,
                 bg: C_TEAL.withAlpha(0.14), border: C_TEAL.withAlpha(0.50), padX: 14, padY: 6)

        // JSON field rows synced to issuer (265.0), policy (266.0), result (267.0), tier (268.0)
        let rows: [(String, String, Double, RGBA)] = [
            ("issuer",       "\"mettle.sh\"",                  264.8, C_TEAL_HI),
            ("policy",       "\"mettle-policy-v1\"",           265.8, C_TEXT),
            ("result",       "\"passed\"",                     266.8, C_TEAL_HI),
            ("tier",         "\"bronze\"  // Suites 1–5",      267.8, C_GOLD),
            ("expires_in",   "3600s  (1 hour)",                275.6, C_SKY),
            ("jti",          "\"cred_9f4a…c21e\"  (revocable)",278.2, C_MUTED),
        ]
        let boxRect = CGRect(x: cRect.minX + 30, y: cRect.minY + 74, width: cRect.width - 60, height: 326)
        fillRoundedRect(ctx, boxRect, radius: 14, fill: C_INSET, stroke: C_BORDER_W)
        for (i, r) in rows.enumerated() {
            let rp = ramp(t, r.2, 0.5)
            let ry = boxRect.minY + 22 + Double(i) * 48.0
            drawText(ctx, "\"\(r.0)\":", x: boxRect.minX + 26, y: ry, font: assets.ctFont(assets.monoMed, size: 19), color: C_SUBTLE.withAlpha(0.35 + 0.65 * rp))
            drawText(ctx, r.1, x: boxRect.minX + 216, y: ry, font: assets.ctFont(assets.monoMed, size: 19), color: r.3.withAlpha(0.25 + 0.75 * rp))
        }

        // Signature Verification Seal (269.7s)
        let sigIn = ramp(t, 269.7, 0.8)
        if sigIn > 0.01 {
            let sRect = CGRect(x: cRect.minX + 30, y: cRect.minY + 424, width: cRect.width - 60, height: 112)
            fillRoundedRect(ctx, sRect, radius: 14, fill: C_TEAL.withAlpha(0.08), stroke: C_TEAL.withAlpha(0.45 * sigIn), lineWidth: 1.4)
            drawText(ctx, "OFFLINE SIGNATURE CHECK", x: sRect.minX + 24, y: sRect.minY + 20, font: assets.ctFont(assets.monoMed, size: 13.5), color: C_TEAL.withAlpha(sigIn), tracking: 2.0)
            drawText(ctx, "Verifies who issued the record and detects any alteration.", x: sRect.minX + 24, y: sRect.minY + 52, font: assets.ctFont(assets.bodyMed, size: 21), color: C_TEXT.withAlpha(sigIn))
        }
        ctx.restoreGState()
    }

    // Right Top: 1-Hour Expiry & Revocation Card (275.6s)
    let expIn = ramp(t, 275.6, 0.8)
    let eRect = CGRect(x: 984, y: 294 + (1.0 - expIn) * 18.0, width: 826, height: 222)
    drawGlassCard(ctx, rect: eRect, radius: 22, alpha: expIn, accentBorder: C_SKY.withAlpha(0.45))
    if expIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(expIn))
        drawText(ctx, "LIFETIME & REVOCATION", x: eRect.minX + 30, y: eRect.minY + 24, font: assets.ctFont(assets.monoMed, size: 14), color: C_SKY, tracking: 2.2)

        // Radial 60-minute arc
        let dCx = eRect.minX + 102.0
        let dCy = eRect.minY + 132.0
        let dR  = 54.0
        ctx.setStrokeColor(RGBA(hex: 0x1E2538, a: 1.0).cgColor)
        ctx.setLineWidth(7.0)
        ctx.strokeEllipse(in: CGRect(x: dCx - dR, y: dCy - dR, width: dR * 2, height: dR * 2))

        let sweep = -Double.pi * 0.5 + Double.pi * 2.0 * (0.75 + 0.15 * sin(t * 0.4))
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

    // Right Bottom: Current Policy Tier Ceiling (282.2s)
    let tierIn = ramp(t, 282.2, 0.85)
    let tRect = CGRect(x: 984, y: 540 + (1.0 - tierIn) * 18.0, width: 826, height: 318)
    drawGlassCard(ctx, rect: tRect, radius: 22, alpha: tierIn, accentBorder: C_GOLD.withAlpha(0.45))
    if tierIn > 0.01 {
        ctx.saveGState()
        ctx.setAlpha(CGFloat(tierIn))
        drawText(ctx, "CURRENT POLICY · TIER BOUNDARY", x: tRect.minX + 30, y: tRect.minY + 24, font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD, tracking: 2.2)

        let tiers: [(String, String, Bool)] = [
            ("BRONZE", "Highest tier available today · Suites 1–5",              true),
            ("SILVER", "Not issued · self-report suites excluded",              false),
            ("GOLD",   "Not issued · self-report suites excluded",              false),
        ]
        for (i, tr) in tiers.enumerated() {
            let ry = tRect.minY + 66 + Double(i) * 66.0
            let rr = CGRect(x: tRect.minX + 28, y: ry, width: tRect.width - 56, height: 54)
            fillRoundedRect(ctx, rr, radius: 12,
                            fill: tr.2 ? C_TEAL.withAlpha(0.11) : C_INSET,
                            stroke: tr.2 ? C_TEAL.withAlpha(0.58) : C_BORDER_W, lineWidth: tr.2 ? 1.5 : 1.0)
            drawText(ctx, tr.0, x: rr.minX + 20, y: rr.minY + 15, font: assets.ctFont(assets.monoMed, size: 18), color: tr.2 ? C_TEAL_HI : C_SUBTLE)
            drawText(ctx, tr.1, x: rr.minX + 146, y: rr.minY + 16, font: assets.ctFont(assets.bodyReg, size: 17), color: tr.2 ? C_TEXT : C_SUBTLE)
        }

        drawText(ctx, "Summarises passed suites; certifies no property from a suite name.",
                 x: tRect.minX + 30, y: tRect.maxY - 38, font: assets.ctFont(assets.bodyMed, size: 16.5), color: C_GOLD)
        ctx.restoreGState()
    }

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 09: Putting Evidence to Work (300.07s -> 335.30s)
// ============================================================================

func drawScene09EvidenceAtWork(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 300.07, 335.30)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    drawSceneHeader(ctx, assets: assets, eyebrow: "09  /  PUTTING EVIDENCE TO WORK",
                    line1: "One signal in a", line2: "wider assessment.", enter: ramp(t, 300.4, 0.9))

    // Three Proportionate Use-Case Cards (301.2s, 305.5s, 309.5s)
    let uses: [(String, String, String, Double)] = [
        ("01", "Research Comparisons",   "Compare challenge performance across controlled, versioned sessions.",         301.2),
        ("02", "Low-Risk Sandboxes",     "Support bounded participation where stakes are modest and reversible.",        305.6),
        ("03", "Supplemental Signal",    "Contribute one measurable input inside a broader risk assessment.",            309.5),
    ]
    let cardW = 544.0
    let cardGap = 34.0
    for (i, u) in uses.enumerated() {
        let p = ramp(t, u.3, 0.7)
        let cx = 110.0 + Double(i) * (cardW + cardGap)
        let r = CGRect(x: cx, y: 300 + (1.0 - p) * 20.0, width: cardW, height: 244)
        drawGlassCard(ctx, rect: r, radius: 20, alpha: p, accentBorder: C_TEAL.withAlpha(0.42))
        if p > 0.01 {
            ctx.saveGState()
            ctx.setAlpha(CGFloat(p))
            drawText(ctx, u.0, x: r.minX + 28, y: r.minY + 24, font: assets.ctFont(assets.monoMed, size: 15), color: C_TEAL)
            drawText(ctx, u.1, x: r.minX + 28, y: r.minY + 62, font: assets.ctFont(assets.displayBold, size: 28), color: C_TEXT)
            drawWrappedText(ctx, u.2, x: r.minX + 28, y: r.minY + 112, width: r.width - 56,
                            font: assets.ctFont(assets.bodyReg, size: 19), color: C_MUTED, lineHeight: 29)
            ctx.restoreGState()
        }
    }

    // Relying Party Decision Bar (314.3s)
    let rpIn = ramp(t, 314.3, 0.8)
    if rpIn > 0.01 {
        let rpRect = CGRect(x: 110, y: 576 + (1.0 - rpIn) * 14.0, width: 1700, height: 86)
        drawGlassCard(ctx, rect: rpRect, radius: 16, alpha: rpIn, accentBorder: C_SKY.withAlpha(0.44))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(rpIn))
        drawPill(ctx, text: "RELYING PARTY", x: rpRect.minX + 26, y: rpRect.minY + 23,
                 font: assets.ctFont(assets.monoMed, size: 13.5), color: C_SKY,
                 bg: C_SKY.withAlpha(0.12), border: C_SKY.withAlpha(0.45), padX: 16, padY: 8)
        drawText(ctx, "Makes its own authorization decision using evidence and controls matched to the stakes.",
                 x: rpRect.minX + 216, y: rpRect.minY + 29, font: assets.ctFont(assets.bodyMed, size: 22), color: C_TEXT)
        ctx.restoreGState()
    }

    // High-Stakes Assurance Boundary Strip (320.8s)
    let hsIn = ramp(t, 320.8, 0.85)
    if hsIn > 0.01 {
        let hsRect = CGRect(x: 110, y: 690 + (1.0 - hsIn) * 18.0, width: 1700, height: 194)
        drawGlassCard(ctx, rect: hsRect, radius: 20, alpha: hsIn, accentBorder: C_GOLD.withAlpha(0.48))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(hsIn))
        drawText(ctx, "HIGH-STAKES DECISIONS · REQUIRE THEIR OWN ASSURANCE",
                 x: hsRect.minX + 32, y: hsRect.minY + 24, font: assets.ctFont(assets.monoMed, size: 14), color: C_GOLD, tracking: 2.2)

        let domains: [(String, Double)] = [
            ("Identity",           321.0),
            ("Privileged access",  322.0),
            ("Trading",            323.0),
            ("Deployment",         323.9),
        ]
        let dw = 386.0
        for (i, d) in domains.enumerated() {
            let dp = ramp(t, d.1, 0.5)
            let dx = hsRect.minX + 32.0 + Double(i) * (dw + 30.0)
            let dr = CGRect(x: dx, y: hsRect.minY + 68, width: dw, height: 94)
            fillRoundedRect(ctx, dr, radius: 14, fill: C_INSET, stroke: C_GOLD.withAlpha(0.42 * dp), lineWidth: 1.2)
            drawText(ctx, d.0, x: dr.minX + 22, y: dr.minY + 18, font: assets.ctFont(assets.displayBold, size: 25), color: C_TEXT.withAlpha(dp))
            drawText(ctx, "SEPARATE CONTROLS REQUIRED", x: dr.minX + 22, y: dr.minY + 56, font: assets.ctFont(assets.monoReg, size: 12), color: C_GOLD.withAlpha(0.85 * dp), tracking: 1.4)
        }
        ctx.restoreGState()
    }

    drawFooterNote(ctx, assets: assets,
                   text: "Most useful when its scope is clear and paired with the other evidence a decision needs.",
                   accent: C_MUTED, enter: ramp(t, 326.7, 0.9))

    ctx.restoreGState()
}

// ============================================================================
// MARK: - Scene 10: Explore METTLE (335.30s -> 371.07s)
// ============================================================================

func drawScene10ExploreMettle(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = sceneAlpha(t, 335.30, TOTAL_DURATION, fadeIn: 0.9, fadeOut: 1.2)
    if a <= 0.001 { return }

    ctx.saveGState()
    ctx.setAlpha(CGFloat(a))

    // Right: Closing Witnessed Flame Astrolabe bookend
    let astroIn = ramp(t, 335.6, 1.5)
    drawMettleAstrolabe(ctx, cx: 1420, cy: 525, radius: 280 * (0.90 + 0.10 * astroIn),
                        t: t, assets: assets, alpha: astroIn, ringBoosts: (1.08, 1.0, 1.0))

    // Left hero stack
    let titleIn = ramp(t, 336.0, 1.0)
    let dy = (1.0 - titleIn) * 26.0
    drawText(ctx, "APACHE 2.0 OPEN SOURCE", x: 110, y: 162 + dy, font: assets.ctFont(assets.monoMed, size: 17), color: C_TEAL.withAlpha(titleIn), tracking: 3.4)
    drawText(ctx, "Measure your", x: 110, y: 208 + dy, font: assets.ctFont(assets.displayBold, size: 86), color: C_TEXT.withAlpha(titleIn), tracking: -2.4)
    drawText(ctx, "mettle.", x: 110, y: 300 + dy, font: assets.ctFont(assets.displayBold, size: 86), color: C_TEAL.withAlpha(titleIn), tracking: -2.4)
    drawAccentRule(ctx, x: 110, y: 416, width: 120, progress: ramp(t, 337.0, 0.9))

    // Two Entry-Point Cards: Local CLI + Server API (340.6s & 346.0s)
    let cliIn = ramp(t, 340.6, 0.8)
    let apiIn = ramp(t, 345.8, 0.8)

    if cliIn > 0.01 {
        let r1 = CGRect(x: 110, y: 454 + (1.0 - cliIn) * 16.0, width: 452, height: 158)
        drawGlassCard(ctx, rect: r1, radius: 18, alpha: cliIn, accentBorder: C_TEAL.withAlpha(0.40))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(cliIn))
        drawText(ctx, "LOCAL CLI · UNSIGNED", x: r1.minX + 24, y: r1.minY + 22, font: assets.ctFont(assets.monoMed, size: 13), color: C_TEAL, tracking: 2.0)
        fillRoundedRect(ctx, CGRect(x: r1.minX + 24, y: r1.minY + 54, width: r1.width - 48, height: 48), radius: 10, fill: C_INSET, stroke: C_BORDER_W)
        drawText(ctx, "$ pip install mettle-verifier", x: r1.minX + 38, y: r1.minY + 67, font: assets.ctFont(assets.monoMed, size: 18), color: C_TEAL_HI)
        drawText(ctx, "Local screening without a server.", x: r1.minX + 24, y: r1.minY + 116, font: assets.ctFont(assets.bodyReg, size: 16), color: C_MUTED)
        ctx.restoreGState()
    }

    if apiIn > 0.01 {
        let r2 = CGRect(x: 586, y: 454 + (1.0 - apiIn) * 16.0, width: 452, height: 158)
        drawGlassCard(ctx, rect: r2, radius: 18, alpha: apiIn, accentBorder: C_GOLD.withAlpha(0.42))
        ctx.saveGState()
        ctx.setAlpha(CGFloat(apiIn))
        drawText(ctx, "SERVER API · SIGNED", x: r2.minX + 24, y: r2.minY + 22, font: assets.ctFont(assets.monoMed, size: 13), color: C_GOLD, tracking: 2.0)
        fillRoundedRect(ctx, CGRect(x: r2.minX + 24, y: r2.minY + 54, width: r2.width - 48, height: 48), radius: 10, fill: C_INSET, stroke: C_BORDER_W)
        drawText(ctx, "POST /api/mettle/sessions", x: r2.minX + 38, y: r2.minY + 67, font: assets.ctFont(assets.monoMed, size: 18), color: C_TEXT)
        drawText(ctx, "Time-limited, revocable VCP credentials.", x: r2.minX + 24, y: r2.minY + 116, font: assets.ctFont(assets.bodyReg, size: 16), color: C_MUTED)
        ctx.restoreGState()
    }

    // 3-Step Starting Checklist (352.6s)
    let stepIn = ramp(t, 352.6, 0.8)
    if stepIn > 0.01 {
        let steps: [(String, Double)] = [
            ("1 · Read documented challenges",   352.8),
            ("2 · Review assurance boundary",    355.0),
            ("3 · Check credential status",      357.8),
        ]
        var sx = 110.0
        for (txt, st) in steps {
            let sp = ramp(t, st, 0.55)
            let w = drawPill(ctx, text: txt, x: sx, y: 646 + (1.0 - sp) * 12.0,
                             font: assets.ctFont(assets.monoMed, size: 14.5), color: C_TEXT,
                             bg: C_INSET, border: C_BORDER_W, padX: 16, padY: 10, alpha: sp)
            sx += w + 14
        }
    }

    // Closing URL & Creed Space Sign-off (361.0s)
    let urlIn = ramp(t, 361.0, 0.9)
    if urlIn > 0.01 {
        let yUrl = 742.0 + (1.0 - urlIn) * 14.0
        let w = drawPill(ctx, text: "mettle.sh", x: 110, y: yUrl,
                         font: assets.ctFont(assets.monoMed, size: 26), color: C_TEAL_HI,
                         bg: RGBA(hex: 0x0E1624, a: 0.92), border: C_TEAL.withAlpha(0.60), padX: 28, padY: 14, alpha: urlIn)
        drawText(ctx, "Source, integration guide & research questions  ·  Creed Space",
                 x: 110 + w + 26, y: yUrl + 18, font: assets.ctFont(assets.bodyReg, size: 21), color: C_MUTED.withAlpha(urlIn))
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

    if t < 34.4              { drawScene01ReverseQuestion(ctx, t: t, assets: assets) }
    if t >= 32.4 && t < 69.5 { drawScene02BoundedExperiment(ctx, t: t, assets: assets) }
    if t >= 67.5 && t < 110.2{ drawScene03InsideAChallenge(ctx, t: t, assets: assets) }
    if t >= 108.2 && t < 148.0{ drawScene04TwelveLenses(ctx, t: t, assets: assets) }
    if t >= 146.0 && t < 184.9{ drawScene05QuestionsAndEvidence(ctx, t: t, assets: assets) }
    if t >= 182.9 && t < 221.8{ drawScene06GovernanceClaim(ctx, t: t, assets: assets) }
    if t >= 219.8 && t < 258.9{ drawScene07ProtectingExperiment(ctx, t: t, assets: assets) }
    if t >= 256.9 && t < 301.2{ drawScene08PortableResult(ctx, t: t, assets: assets) }
    if t >= 299.2 && t < 336.5{ drawScene09EvidenceAtWork(ctx, t: t, assets: assets) }
    if t >= 334.4            { drawScene10ExploreMettle(ctx, t: t, assets: assets) }

    drawGlobalChrome(ctx, t: t, assets: assets)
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

if assetsDir.isEmpty {
    fputs("Usage: render_trailer --assets <dir> [--stills --out <dir> | --pipe | --poster <png>]\n", stderr)
    exit(2)
}

let assets = Assets(assetsDir: assetsDir)
let backdrop = SilkWaveBackdrop()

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
    // Crisp settled opening hero frame at t = 29.8s (headline + pillars + question + astrolabe all settled)
    renderFrame(ctx, frame: Int(round(29.8 * FPS)), backdrop: backdrop, assets: assets)
    if let img = ctx.makeImage() {
        savePNG(img, to: posterPath)
        fputs("Saved poster PNG to \(posterPath)\n", stderr)
    }
    if mode == "poster-only" { exit(0) }
}

if mode == "stills" {
    let stillsDir = outDir.isEmpty ? (assetsDir + "/stills") : outDir
    try? FileManager.default.createDirectory(atPath: stillsDir, withIntermediateDirectories: true)
    let samples: [(String, Double)] = [
        ("01a-checkbox",    4.0),
        ("01b-hero",       29.8),
        ("02-experiment",  62.0),
        ("03-challenge",  105.0),
        ("04a-suites",    128.0),
        ("04b-consent",   142.0),
        ("05-questions",  176.0),
        ("06-governance", 216.0),
        ("07-controls",   254.0),
        ("08-credential", 292.0),
        ("09-uses",       329.0),
        ("10-close",      366.0),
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
