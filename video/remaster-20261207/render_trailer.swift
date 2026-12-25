import Foundation
import CoreGraphics
import CoreText
import ImageIO
import UniformTypeIdentifiers

// ============================================================================
// METTLE Explainer Film — Procedural 1080p CoreGraphics / CoreText Renderer
// 100% project-authored, deterministic, zero AI video or images.
// Word-synced to the 2:00 (120.0s) Gemini 3.8 narration & Lyria 3 Pro score.
// Every product string on screen is listed with its source in video/README.md.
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
let C_INSET    = RGBA(hex: 0x0A0D18, a: 0.96)
let C_BORDER   = RGBA(hex: 0x2DD4BF, a: 0.22)
let C_BORDER_W = RGBA(hex: 0xE2E8F0, a: 0.13)
let C_TEXT     = RGBA(hex: 0xF1F5F9)
let C_MUTED    = RGBA(hex: 0x9CA3B8)
let C_SUBTLE   = RGBA(hex: 0x6F7891)
let C_TEAL     = RGBA(hex: 0x2DD4BF)
let C_TEAL_HI  = RGBA(hex: 0x5EEAD4)
let C_GOLD     = RGBA(hex: 0xE6BE7A)
let C_SKY      = RGBA(hex: 0x7CC4FA)
let C_ROSE     = RGBA(hex: 0xF87171)

// MARK: - Assets & Fonts

final class Assets {
    var displayBold: CGFont!
    var displayMed: CGFont!
    var bodyMed: CGFont!
    var bodySemi: CGFont!
    var monoMed: CGFont!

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
        bodyMed     = loadFont(fDir + "Inter-Medium.ttf")
        bodySemi    = loadFont(fDir + "Inter-SemiBold.ttf")
        monoMed     = loadFont(fDir + "JetBrainsMono-Medium.ttf")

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
        // A fixed one-level grain keeps the dark gradients from banding once encoded.
        let px = ptr.assumingMemoryBound(to: UInt8.self)
        var seed: UInt32 = 0x4D455454
        for i in 0..<(W * H) {
            seed = seed &* 1664525 &+ 1013904223
            let step = Int((seed >> 24) % 3) - 1
            for k in 0..<3 { px[i * 4 + k] = UInt8(clamping: Int(px[i * 4 + k]) + step) }
        }
        return ptr
    }

    private func loadFont(_ path: String) -> CGFont {
        guard let provider = CGDataProvider(filename: path),
              let font = CGFont(provider) else {
            fatalError("Failed to load font: \(path)")
        }
        return font
    }

    private var ctFonts: [String: CTFont] = [:]

    func ctFont(_ cgFont: CGFont, size: CGFloat) -> CTFont {
        let key = "\(cgFont.postScriptName as String? ?? "")-\(size)"
        if let font = ctFonts[key] { return font }
        let font = CTFontCreateWithGraphicsFont(cgFont, size, nil, nil)
        ctFonts[key] = font
        return font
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

/// Stops the render if a font lacks a glyph; CoreText would quietly borrow another font.
private var checkedText = Set<String>()
func requireGlyphs(_ text: String, font: CTFont) {
    let name = CTFontCopyPostScriptName(font) as String
    if !checkedText.insert(name + text).inserted { return }
    let chars = Array(text.utf16)
    var glyphs = [CGGlyph](repeating: 0, count: chars.count)
    if !CTFontGetGlyphsForCharacters(font, chars, &glyphs, chars.count) {
        fatalError("\(name) has no glyph for part of: \(text)")
    }
}

@discardableResult
func drawText(_ ctx: CGContext, _ text: String, x: Double, y: Double, font: CTFont, color: RGBA,
              tracking: Double = 0, align: Int = 0) -> Double {
    requireGlyphs(text, font: font)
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

        // Most present in the opening and closing scenes, quieter under the middle ones.
        let isBookend = clamp01((1.0 - smoothstep(17.0, 24.0, t)) + smoothstep(96.0, 103.0, t))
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
        let intensity = lerp(0.72, 0.42, isMidDark)

        // Pre-rendered radial glow sprites (zero per-frame radial gradient math)
        let brassMood = smoothstep(74.0, 80.0, t) * (1.0 - smoothstep(93.0, 99.0, t))
        let glowX = Double(W) * (0.68 - sin(t * 0.028) * 0.05)
        let glowY = Double(H) * lerp(0.58, 0.72, isMidDark)
        let r1 = 840.0
        drawImageTopLeft(ctx, assets.glowTealImg,
                         rect: CGRect(x: glowX - r1, y: glowY - r1, width: r1 * 2, height: r1 * 2),
                         alpha: (0.09 - 0.028 * brassMood) * intensity)
        let r2 = 620.0
        let gx2 = Double(W) * 0.26
        let gy2 = Double(H) * 0.80
        let low = CGRect(x: gx2 - r2, y: gy2 - r2, width: r2 * 2, height: r2 * 2)
        drawImageTopLeft(ctx, assets.glowSkyImg, rect: low, alpha: 0.038 * intensity * (1 - brassMood))
        drawImageTopLeft(ctx, assets.glowGoldImg, rect: low, alpha: 0.068 * brassMood)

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

// MARK: - The METTLE Mark

// Path data copied from static/mettle-mark.svg (100 x 100 units). make_assets.py
// fails if the two ever differ.
let MARK_LEFT_RAIL = "M 20.5 39 C 15.5 51, 17 63, 26 71 C 31.8 76.2, 38.5 79.4, 44.5 80.4"
let MARK_RIGHT_RAIL = "M 79.5 39 C 84.5 51, 83 63, 74 71 C 68.2 76.2, 61.5 79.4, 55.5 80.4"
let MARK_FLAME = "M 61 12 C 56 20, 47 25, 42 33 C 36.5 41.5, 36 51, 41.5 58 C 46 63.8, 54 65.8, 60 62.5 C 66.5 59, 69 51, 66.5 44 C 64.5 38.5, 59.5 36.5, 57 29 C 57.8 23.5, 59.8 17.5, 61 12 Z"
let MARK_LEFT_HALF = "M 56 8 C 49 26, 56 38, 49.5 50 C 47 56, 49 61, 52 66 L 52 100 L 0 100 L 0 0 L 56 0 Z"

func svgPath(_ d: String) -> CGPath {
    let path = CGMutablePath()
    let tokens = d.replacingOccurrences(of: ",", with: " ").split(separator: " ").map(String.init)
    var i = 0
    func point() -> CGPoint {
        defer { i += 2 }
        return CGPoint(x: Double(tokens[i])!, y: Double(tokens[i + 1])!)
    }
    while i < tokens.count {
        let op = tokens[i]
        i += 1
        switch op {
        case "M": path.move(to: point())
        case "L": path.addLine(to: point())
        case "C":
            let c1 = point(), c2 = point()
            path.addCurve(to: point(), control1: c1, control2: c2)
        case "Z": path.closeSubpath()
        default: fatalError("Unsupported SVG path command \(op)")
        }
    }
    return path
}

let markLeftRail = svgPath(MARK_LEFT_RAIL)
let markRightRail = svgPath(MARK_RIGHT_RAIL)
let markFlame = svgPath(MARK_FLAME)
let markLeftHalf = svgPath(MARK_LEFT_HALF)

/// Draws the mark as vectors. `sweep` in 0...1 passes a band of light across the ink.
func drawMark(_ ctx: CGContext, cx: Double, cy: Double, size: Double, alpha: Double, sweep: Double = -1) {
    if alpha <= 0.002 { return }
    ctx.saveGState()
    ctx.setAlpha(CGFloat(clamp01(alpha)))
    ctx.translateBy(x: CGFloat(cx - size / 2), y: CGFloat(cy - size / 2))
    ctx.scaleBy(x: CGFloat(size / 100), y: CGFloat(size / 100))
    ctx.beginTransparencyLayer(in: CGRect(x: 0, y: 0, width: 100, height: 100), auxiliaryInfo: nil)
    ctx.setStrokeColor(C_TEAL.cgColor)
    ctx.setFillColor(C_TEAL.cgColor)
    ctx.setLineCap(.round)
    func stroke(_ p: CGPath, _ width: CGFloat) {
        ctx.addPath(p)
        ctx.setLineWidth(width)
        ctx.strokePath()
    }
    stroke(markLeftRail, 6)
    stroke(markRightRail, 6)
    ctx.setBlendMode(.clear)
    stroke(markRightRail, 3.4)
    ctx.setBlendMode(.normal)
    stroke(markRightRail, 1.3)

    ctx.saveGState()
    ctx.translateBy(x: -4.4, y: -3.15)
    ctx.scaleBy(x: 1.075, y: 1.075)
    ctx.saveGState()
    ctx.addPath(markLeftHalf)
    ctx.clip()
    ctx.addPath(markFlame)
    ctx.fillPath()
    ctx.restoreGState()
    // The lines run on under the solid half, so no seam shows where the two meet.
    ctx.addPath(markFlame)
    ctx.clip()
    for y in stride(from: 18.0, through: 58.0, by: 8.0) {
        ctx.fill(CGRect(x: 30, y: y - 1.4, width: 44, height: 2.8))
    }
    ctx.restoreGState()

    if sweep > 0 && sweep < 1 {
        let x0 = 100 * (-0.35 + 1.7 * sweep)
        let light = CGGradient(colorsSpace: colorSpace, colors: [
            RGBA(hex: 0xFFE69F, a: 0).cgColor, RGBA(hex: 0xFFE9B6, a: 0.21).cgColor,
            RGBA(hex: 0xFFFFED, a: 0.63).cgColor, RGBA(hex: 0xFFEDB8, a: 0).cgColor
        ] as CFArray, locations: [0, 0.43, 0.54, 1])!
        ctx.setBlendMode(.sourceAtop)
        ctx.drawLinearGradient(light, start: CGPoint(x: x0 - 14, y: 50), end: CGPoint(x: x0 + 14, y: 56.6), options: [])
    }
    ctx.endTransparencyLayer()
    ctx.restoreGState()
}

// MARK: - Shared Drawing Vocabulary

/// Fades everything inside as one image, so overlapping parts never show through each other.
func withAlpha(_ ctx: CGContext, _ alpha: Double, dy: Double = 0, _ body: () -> Void) {
    if alpha <= 0.002 { return }
    ctx.saveGState()
    if dy != 0 { ctx.translateBy(x: 0, y: CGFloat(dy)) }
    if alpha >= 0.999 {
        body()
    } else {
        ctx.setAlpha(CGFloat(alpha))
        ctx.beginTransparencyLayer(auxiliaryInfo: nil)
        body()
        ctx.endTransparencyLayer()
    }
    ctx.restoreGState()
}

/// Rises 18 px into place as it fades in.
func reveal(_ ctx: CGContext, _ t: Double, at start: Double, dur: Double = 0.6, rise: Double = 18, _ body: () -> Void) {
    let p = ramp(t, start, dur)
    withAlpha(ctx, p, dy: (1 - p) * rise, body)
}

/// Soft elliptical light (or, with a dark colour, shade).
func drawMist(_ ctx: CGContext, cx: Double, cy: Double, rx: Double, ry: Double, color: RGBA, alpha: Double) {
    if alpha < 0.0002 { return }
    let stops = [0.0, 0.24, 0.54, 0.82, 1.0]
    let colors = stops.map { color.withAlpha(alpha * pow(1 - $0 * $0, 2.6)).cgColor }
    let grad = CGGradient(colorsSpace: colorSpace, colors: colors as CFArray, locations: stops.map { CGFloat($0) })!
    ctx.saveGState()
    ctx.translateBy(x: CGFloat(cx), y: CGFloat(cy))
    ctx.scaleBy(x: CGFloat(rx), y: CGFloat(ry))
    ctx.drawRadialGradient(grad, startCenter: .zero, startRadius: 0, endCenter: .zero, endRadius: 1, options: [])
    ctx.restoreGState()
}

/// A small travelling glint.
func drawShine(_ ctx: CGContext, x: Double, y: Double, color: RGBA, alpha: Double, scale s: Double = 1) {
    if alpha < 0.001 { return }
    drawMist(ctx, cx: x, cy: y, rx: 53 * s, ry: 53 * s, color: color, alpha: 0.37 * alpha)
    drawMist(ctx, cx: x, cy: y, rx: 59 * s, ry: 4 * s, color: color, alpha: 0.9 * alpha)
    drawMist(ctx, cx: x, cy: y, rx: 7 * s, ry: 22 * s, color: RGBA(hex: 0xFFF9D8), alpha: 0.56 * alpha)
    ctx.setFillColor(RGBA(hex: 0xFFFBED, a: clamp01(alpha)).cgColor)
    ctx.fillEllipse(in: CGRect(x: x - 3.4 * s, y: y - 3.4 * s, width: 6.8 * s, height: 6.8 * s))
}

func drawLine(_ ctx: CGContext, _ x0: Double, _ y0: Double, _ x1: Double, _ y1: Double, color: RGBA, width: Double) {
    ctx.setStrokeColor(color.cgColor)
    ctx.setLineWidth(CGFloat(width))
    ctx.setLineCap(.round)
    ctx.strokeLineSegments(between: [CGPoint(x: x0, y: y0), CGPoint(x: x1, y: y1)])
}

/// Hairline that draws itself from the left.
func drawRule(_ ctx: CGContext, x: Double, y: Double, width: Double, progress: Double, alpha: Double = 0.2) {
    let w = width * clamp01(progress)
    if w < 1 { return }
    ctx.setFillColor(RGBA(hex: 0x94A3B8, a: alpha).cgColor)
    ctx.fill(CGRect(x: x, y: y, width: w, height: 1.5))
}

/// One soft vertical bar with a bracket on top: the shape the film opens and closes on.
func drawBar(_ ctx: CGContext, x: Double, width: Double, top: Double, bottom: Double,
             light: RGBA, deep: RGBA, cap: RGBA, strength v: Double, fill: (Double, Double) = (0.27, 0.04)) {
    if v <= 0.002 || bottom - top < 1 { return }
    let grad = CGGradient(colorsSpace: colorSpace, colors: [
        light.withAlpha(fill.0 * v).cgColor, deep.withAlpha(fill.1 * v).cgColor
    ] as CFArray, locations: [0, 1])!
    ctx.saveGState()
    ctx.clip(to: CGRect(x: x, y: top, width: width, height: bottom - top))
    ctx.drawLinearGradient(grad, start: CGPoint(x: 0, y: top), end: CGPoint(x: 0, y: bottom), options: [])
    ctx.restoreGState()
    ctx.setStrokeColor(cap.withAlpha(0.48 * v).cgColor)
    ctx.setLineWidth(1.55)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    let drop = min(11, bottom - top)
    ctx.move(to: CGPoint(x: x, y: top + drop))
    ctx.addLine(to: CGPoint(x: x, y: top))
    ctx.addLine(to: CGPoint(x: x + width, y: top))
    ctx.addLine(to: CGPoint(x: x + width, y: top + drop))
    ctx.strokePath()
}

/// Two-line scene headline. It starts below y = 105, where the caption box ends when cues 12 and 13
/// put it at the top; for every other cue, everything stays above y = 940.
func drawHeadline(_ ctx: CGContext, assets: Assets, _ line1: String, _ line2: String, t: Double,
                  at: Double, second: Double, accent: RGBA = C_TEAL) {
    let font = assets.ctFont(assets.displayBold, size: 64)
    reveal(ctx, t, at: at) { drawText(ctx, line1, x: LEFT, y: 132, font: font, color: C_TEXT, tracking: -1.6) }
    reveal(ctx, t, at: second) { drawText(ctx, line2, x: LEFT, y: 204, font: font, color: accent, tracking: -1.6) }
}

let LEFT = 110.0
let RIGHT = 1810.0

/// Fades a whole scene in and out through the bare backdrop.
func scene(_ ctx: CGContext, _ t: Double, from start: Double, to end: Double, _ body: () -> Void) {
    if t < start - 0.1 || t > end { return }
    let fadeOut = end >= TOTAL_DURATION ? 0 : smoothstep(end - 0.36, end - 0.02, t)
    withAlpha(ctx, (start <= 0 ? smoothstep(0, 0.4, t) : smoothstep(start - 0.1, start + 0.12, t)) * (1 - fadeOut), dy: -8 * fadeOut, body)
}

// MARK: - Opening and Closing Art

/// Fifteen soft bars rise behind the split flame; three engraved scales answer the narration.
/// `t` runs from the start of the scene. `marks` are the moments each scale lights up.
func drawMeasure(_ ctx: CGContext, t: Double, cx: Double, cy: Double, markAt: Double, marks: [Double]) {
    ctx.saveGState()
    ctx.translateBy(x: CGFloat(cx), y: CGFloat(cy))
    // Quieten the particle backdrop behind the art, then lay in its deep teal ground.
    let ground = smoothstep(-0.03, 0.54, t)
    drawMist(ctx, cx: 0, cy: 0, rx: 640, ry: 560, color: RGBA(hex: 0x06101A), alpha: 0.96 * ground)
    drawMist(ctx, cx: 3, cy: -5, rx: 545, ry: 448, color: RGBA(hex: 0x004444), alpha: 0.33 * ground)
    drawMist(ctx, cx: 0, cy: -23, rx: 358, ry: 372, color: RGBA(hex: 0x057B78), alpha: 0.26 * smoothstep(0, 1.68, t))

    let green = RGBA(hex: 0x35DECD)
    for j in 0..<15 {
        let d = Double(abs(j - 7))
        let x = Double(j - 7) * 46
        let v = smoothstep(0, 1, (t - 0.085 * d) / 1.67)
        let sway = 7 * sin(t * 0.72 + Double(j) * 0.82)
        drawBar(ctx, x: x - 16, width: 32, top: (-295 + d * 34 + sway) * v, bottom: (214 - d * 8) * v,
                light: RGBA(hex: 0x24BBAE), deep: RGBA(hex: 0x0D615F), cap: green, strength: v)
    }
    drawMist(ctx, cx: 0, cy: -38, rx: 303, ry: 267, color: RGBA(hex: 0x02111D), alpha: 0.84)

    let a = smoothstep(0, 1.23, t - markAt)
    drawMark(ctx, cx: 0, cy: -43 + (1 - a) * 27, size: 340, alpha: a, sweep: (t - markAt - 1.21) / 1.42)

    let inks = [RGBA(hex: 0x4DDDC3), RGBA(hex: 0xE6BD79), RGBA(hex: 0x8ABCE5)]
    for j in 0..<3 {
        let sx = Double(j - 1) * 211
        let r = smoothstep(0, 1.62, t - 0.3 - Double(j) * 0.24)
        let focus = smoothstep(0, 1.12, t - marks[j])
        let q = exp(-pow((t - marks[j] - 0.66) / 0.58, 2))
        for n in 0..<19 {
            let p = Double(n) / 18
            let x = sx + (p - 0.5) * 179
            let glow = sin(.pi * focus) * exp(-pow((p - focus) * 5, 2))
            let height = ((n % 3 == 0 ? 28.0 : 13.0) + 21 * glow) * smoothstep(0, 1, (r - p + 0.1) * 10)
            if height < 0.5 { continue }
            drawLine(ctx, x, 235, x, 235 - height, color: inks[j].withAlpha(clamp01(r * (0.38 + 0.23 * focus + 0.33 * glow))), width: 2.35)
        }
        if r > 0.01 {
            drawLine(ctx, sx - 91, 246, sx - 91 + 182 * r, 246, color: inks[j].withAlpha(0.88 * r), width: 1.76)
        }
        drawShine(ctx, x: sx + (focus - 0.5) * 177, y: 244, color: inks[j], alpha: q)
    }
    ctx.restoreGState()
}

// MARK: - Persistent Header

/// The mark and name sit above the middle scenes. The first and last already show the mark large.
func drawHeader(_ ctx: CGContext, t: Double, assets: Assets) {
    let a = smoothstep(API_IN, API_IN + 0.5, t) * (1 - smoothstep(CLOSE_IN - 0.45, CLOSE_IN - 0.05, t))
    withAlpha(ctx, a) {
        drawMark(ctx, cx: 132, cy: 82, size: 62, alpha: 1)
        drawText(ctx, "METTLE", x: 176, y: 62, font: assets.ctFont(assets.displayMed, size: 31), color: C_TEXT, tracking: 3)
    }
}

// Scene boundaries fall in the pauses between narrated sentences.
let API_IN = 20.35
let SUITES_IN = 30.80
let CONSENT_IN = 41.92
let CREDENTIAL_IN = 48.05
let TIER_IN = 61.45
let QUESTION_IN = 71.05
let LIMITS_IN = 76.18
let GOVERNANCE_IN = 82.08
let STAKES_IN = 89.92
let CLOSE_IN = 98.80

// ============================================================================
// MARK: - Opening: from the human checkbox to METTLE
// ============================================================================

func drawOpening(_ ctx: CGContext, t: Double, assets: Assets) {
    drawMeasure(ctx, t: t, cx: 1403, cy: 501, markAt: 4.15, marks: [16.55, 17.45, 18.05])

    // "For decades, a checkbox has asked us to prove we are human."
    let leaving = smoothstep(4.12, 4.55, t)
    let entering = ramp(t, 0.45, 0.8)
    withAlpha(ctx, entering * (1 - leaving), dy: (1 - entering) * 22 - 14 * leaving) {
        let card = CGRect(x: LEFT, y: 400, width: 760, height: 202)
        drawGlassCard(ctx, rect: card, radius: 28, accentBorder: C_BORDER_W)
        let box = CGRect(x: card.minX + 52, y: card.midY - 49, width: 98, height: 98)
        fillRoundedRect(ctx, box, radius: 16, fill: C_INSET, stroke: C_TEXT.withAlpha(0.62), lineWidth: 3.5)
        let tick = CGMutablePath()
        tick.move(to: CGPoint(x: box.minX + 24, y: box.minY + 51))
        tick.addLine(to: CGPoint(x: box.minX + 42, y: box.minY + 69))
        tick.addLine(to: CGPoint(x: box.minX + 75, y: box.minY + 31))
        drawPathProgress(ctx, tick, length: 76, progress: easeInOutCubic((t - 3.45) / 0.42), color: C_TEXT, width: 8)
        drawText(ctx, "I am human", x: box.maxX + 42, y: card.midY - 49, font: assets.ctFont(assets.displayMed, size: 76), color: C_TEXT, tracking: -1.5)
    }

    // The name spelled by its own words, each completed as it is spoken.
    let words: [(String, Double)] = [
        ("Machine", 5.25), ("Evaluation", 5.66), ("Through", 6.32),
        ("Turing-inverse", 6.60), ("Logic", 7.55), ("Examination", 7.95),
    ]
    let turned = smoothstep(9.05, 9.42, t)
    if t > 4.5 && turned < 1 {
        withAlpha(ctx, 1 - turned, dy: -14 * turned) {
            let font = assets.ctFont(assets.displayBold, size: 88)
            for (i, word) in words.enumerated() {
                let y = 176 + Double(i) * 106
                let initial = String(word.0.prefix(1))
                let rest = String(word.0.dropFirst())
                reveal(ctx, t, at: 4.52 + Double(i) * 0.07, dur: 0.5, rise: 22) {
                    drawText(ctx, initial, x: LEFT, y: y, font: font, color: C_TEAL, tracking: -2)
                }
                let p = ramp(t, word.1, 0.5)
                let step = measureText(word.0, font: font, tracking: -2) - measureText(rest, font: font, tracking: -2)
                withAlpha(ctx, p) {
                    drawText(ctx, rest, x: LEFT + step - (1 - p) * 16, y: y, font: font, color: C_TEXT, tracking: -2)
                }
            }
        }
    }

    drawHero(ctx, t: t, at: 9.38, assets: assets)
    drawAccentRule(ctx, x: LEFT, y: 546, width: 150, progress: ramp(t, 10.0, 0.8))
    let line = assets.ctFont(assets.bodyMed, size: 44)
    for (i, item) in [("A named, versioned policy", 11.55), ("Tasks built for machine capabilities", 13.35), ("One session", 18.55)].enumerated() {
        reveal(ctx, t, at: item.1) {
            drawText(ctx, item.0, x: LEFT, y: 584 + Double(i) * 66, font: line, color: C_TEXT.withAlpha(0.88), tracking: -0.4)
        }
    }

    // What the three scales measure.
    let label = assets.ctFont(assets.bodySemi, size: 36)
    for (i, item) in [("Answers", 16.75, C_TEAL_HI), ("Timing", 17.6, C_GOLD), ("Scores", 18.2, C_SKY)].enumerated() {
        reveal(ctx, t, at: item.1, dur: 0.5, rise: -10) {
            drawText(ctx, item.0, x: 1403 + Double(i - 1) * 211, y: 768, font: label, color: item.2, align: 1)
        }
    }
}

func drawHero(_ ctx: CGContext, t: Double, at start: Double, assets: Assets) {
    let font = assets.ctFont(assets.displayBold, size: 128)
    reveal(ctx, t, at: start, dur: 0.8, rise: 28) {
        drawText(ctx, "Measure your", x: LEFT - 4, y: 214, font: font, color: C_TEXT, tracking: -3.6)
    }
    reveal(ctx, t, at: start + 0.14, dur: 0.8, rise: 28) {
        drawText(ctx, "mettle.", x: LEFT - 4, y: 346, font: font, color: C_TEAL, tracking: -3.6)
    }
}

/// Strokes the first part of a path of known length.
func drawPathProgress(_ ctx: CGContext, _ path: CGPath, length: Double, progress: Double, color: RGBA, width: Double) {
    let p = clamp01(progress)
    if p <= 0.001 { return }
    ctx.saveGState()
    ctx.setLineDash(phase: 0, lengths: [CGFloat(length * p), CGFloat(length * 4)])
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    ctx.setStrokeColor(color.withAlpha(Double(color.a) * clamp01(p * 6)).cgColor)
    ctx.setLineWidth(CGFloat(width))
    ctx.addPath(path)
    ctx.strokePath()
    ctx.restoreGState()
}

// ============================================================================
// MARK: - Quick API: three fresh tasks
// ============================================================================

/// Digits roll like a counter and settle, left to right, on the generated number.
func drawRollingDigits(_ ctx: CGContext, _ text: String, x: Double, y: Double, font: CTFont, color: RGBA,
                       t: Double, from start: Double, settle: Double) {
    let advance = measureText("0", font: font)
    let height = Double(CTFontGetAscent(font) + CTFontGetDescent(font))
    let window = CGRect(x: x, y: y, width: advance * Double(text.count), height: height)
    ctx.saveGState()
    ctx.clip(to: window)
    ctx.beginTransparencyLayer(auxiliaryInfo: nil)
    for (i, ch) in text.enumerated() {
        let cx = x + Double(i) * advance
        guard let digit = ch.wholeNumberValue else {
            drawText(ctx, String(ch), x: cx, y: y, font: font, color: color)
            continue
        }
        let end = settle - Double(text.count - 1 - i) * 0.07
        let p = clamp01((t - start) / max(0.1, end - start))
        let offset = Double(9 + (i * 7) % 5) * pow(1 - p, 2.4)
        let position = Double(digit) + offset
        let base = floor(position)
        let frac = position - base
        if frac < 0.0005 {
            drawText(ctx, String(ch), x: cx, y: y, font: font, color: color)
            continue
        }
        ctx.saveGState()
        ctx.clip(to: CGRect(x: cx, y: y, width: advance, height: height))
        let edge = 1 - abs(frac - 0.5) * 2
        for k in 0...1 {
            let d = (Int(base) + k) % 10
            let away = k == 0 ? frac : 1 - frac
            drawText(ctx, String(d), x: cx, y: y + (Double(k) - frac) * height, font: font,
                     color: color.withAlpha(Double(color.a) * (1 - 0.55 * edge * away)))
        }
        ctx.restoreGState()
    }
    // Digits dissolve at the top and bottom of the window; a settled digit is clear of both.
    let edges = CGGradient(colorsSpace: colorSpace, colors: [0.0, 1.0, 1.0, 0.0].map { RGBA(0, 0, 0, $0).cgColor } as CFArray,
                           locations: [0, 0.18, 0.86, 1])!
    ctx.setBlendMode(.destinationIn)
    ctx.drawLinearGradient(edges, start: CGPoint(x: 0, y: window.minY), end: CGPoint(x: 0, y: window.maxY), options: [])
    ctx.endTransparencyLayer()
    ctx.restoreGState()
}

func drawQuickAPI(_ ctx: CGContext, t: Double, assets: Assets) {
    drawHeadline(ctx, assets: assets, "Fresh tasks.", "Sub-second precision.", t: t, at: 20.28, second: 20.6)

    // Speed math: two eight-digit numbers, a 500 ms window (mettle/challenger.py).
    // It has the stage to itself, then moves up to make room for the other two.
    ctx.saveGState()
    ctx.translateBy(x: 0, y: CGFloat(150 * (1 - easeInOutCubic((t - 27.15) / 0.65))))
    let big = assets.ctFont(assets.monoMed, size: 86)
    let cell = measureText("0", font: big)
    reveal(ctx, t, at: 20.9, dur: 0.7) {
        drawRollingDigits(ctx, "48172903", x: LEFT, y: 356, font: big, color: C_TEXT, t: t, from: 21.0, settle: 24.2)
        drawText(ctx, "+", x: LEFT + cell * 9, y: 356, font: big, color: C_MUTED)
        drawRollingDigits(ctx, "29035614", x: LEFT + cell * 11, y: 356, font: big, color: C_TEXT, t: t, from: 21.0, settle: 24.75)
    }
    let race = easeInOutCubic((t - 25.8) / 1.1)
    reveal(ctx, t, at: 26.7, dur: 0.45, rise: 0) {
        drawText(ctx, "=", x: LEFT + cell * 20, y: 356, font: big, color: C_MUTED)
        drawText(ctx, "77208517", x: LEFT + cell * 22, y: 356, font: big, color: C_TEAL_HI)
    }

    // The window as an engraved scale, 10 ms to a tick.
    let ruler = ramp(t, 23.6, 1.2)
    let x0 = LEFT, y0 = 545.0, span = 1470.0
    if ruler > 0.01 {
        let reach = 0.284 * race
        for n in 0...50 {
            let p = Double(n) / 50
            let on = smoothstep(0, 1, (ruler * 1.1 - p) * 10)
            if on <= 0.01 { continue }
            let lit = race > 0 && p <= reach + 0.001
            let near = race > 0 && race < 1 ? exp(-pow((p - reach) * 26, 2)) : 0
            let h = ((n % 10 == 0 ? 42.0 : (n % 5 == 0 ? 30.0 : 18.0)) + 16 * near) * on
            drawLine(ctx, x0 + p * span, y0, x0 + p * span, y0 - h, color: (lit ? C_TEAL : C_GOLD).withAlpha(on * (lit ? 0.95 : 0.5)), width: 3)
        }
        drawLine(ctx, x0, y0 + 14, x0 + span * ruler, y0 + 14, color: C_GOLD.withAlpha(0.6 * ruler), width: 2.5)
        if race > 0 {
            drawLine(ctx, x0, y0 + 14, x0 + span * reach, y0 + 14, color: C_TEAL, width: 5)
            drawShine(ctx, x: x0 + span * reach, y: y0 + 14, color: C_TEAL_HI, alpha: smoothstep(0, 0.1, race) * (1 - 0.55 * smoothstep(26.7, 27.6, t)))
        }
        let unit = assets.ctFont(assets.monoMed, size: 44)
        reveal(ctx, t, at: 24.4, rise: 0) { drawText(ctx, "500 ms", x: RIGHT, y: 517, font: unit, color: C_GOLD, align: 2) }
        reveal(ctx, t, at: 26.8, dur: 0.45, rise: -8) {
            drawText(ctx, "142 ms", x: x0 + span * 0.284, y: 577, font: unit, color: C_TEAL_HI, align: 1)
        }
    }

    ctx.restoreGState()

    // Token sequence: K + six hex digits, then an arithmetic run; the fifth is the answer.
    drawRule(ctx, x: LEFT, y: 676, width: RIGHT - LEFT, progress: ramp(t, 27.6, 0.8))
    let token = assets.ctFont(assets.monoMed, size: 41)
    let pitch = (RIGHT - LEFT - measureText("K7f3a9c-41208", font: token)) / 4
    for (i, value) in ["41208", "41821", "42434", "43047", "43660"].enumerated() {
        let x = LEFT + Double(i) * pitch
        reveal(ctx, t, at: 27.78 + Double(i) * 0.1, dur: 0.5) {
            if i < 4 {
                drawText(ctx, "K7f3a9c-" + value, x: x, y: 710, font: token, color: C_TEXT)
            } else {
                let w = drawText(ctx, "K7f3a9c-", x: x, y: 710, font: token, color: C_TEAL_HI)
                let solved = ramp(t, 28.55, 0.45)
                drawText(ctx, "___", x: x + w, y: 710, font: token, color: C_MUTED.withAlpha(1 - solved))
                drawText(ctx, value, x: x + w, y: 710, font: token, color: C_TEAL_HI.withAlpha(solved))
            }
        }
    }

    // Instruction following, word for word from the generator.
    drawRule(ctx, x: LEFT, y: 798, width: RIGHT - LEFT, progress: ramp(t, 28.65, 0.8))
    reveal(ctx, t, at: 28.8, dur: 0.55) {
        let w = drawText(ctx, "Start your response with the exact token ", x: LEFT, y: 836, font: assets.ctFont(assets.bodyMed, size: 44), color: C_TEXT, tracking: -0.4)
        drawText(ctx, "'m4c81e07a2b'", x: LEFT + w + 4, y: 834, font: assets.ctFont(assets.monoMed, size: 44), color: C_TEAL_HI)
    }
}

// ============================================================================
// MARK: - Authenticated API: twelve suites, and the one that needs consent
// ============================================================================

let SUITES = [
    "Adversarial Robustness", "Machine-Oriented Capabilities", "Self-Reference", "Social & Temporal",
    "Inverse Turing", "Anti-Thrall Probes", "Agency Probes", "Counter-Coaching",
    "Intent & Provenance", "Novel Reasoning", "Governance Self-Report", "LLM-Dynamic Verification",
]

func drawSuites(_ ctx: CGContext, t: Double, assets: Assets) {
    drawHeadline(ctx, assets: assets, "Twelve research suites.", "Expected answers stay on the server.", t: t, at: 30.7, second: 36.1)
    let focus = smoothstep(39.4, 40.2, t)
    let name = assets.ctFont(assets.displayMed, size: 44)
    let number = assets.ctFont(assets.monoMed, size: 34)
    for (i, suite) in SUITES.enumerated() {
        let x = i < 6 ? LEFT : 990.0
        let y = 342 + Double(i % 6) * 96
        let start = 32.0 + Double(i) * 0.2
        let last = i == 11
        let ink = last ? lerp(1, 1, focus) : lerp(1, 0.3, focus)
        reveal(ctx, t, at: start, dur: 0.5, rise: 14) {
            let accent = last ? mix(C_TEAL, C_SKY, focus) : C_TEAL
            drawText(ctx, String(format: "%02d", i + 1), x: x, y: y + 9, font: number, color: accent.withAlpha(ink))
            drawText(ctx, suite, x: x + 68, y: y, font: name, color: C_TEXT.withAlpha(ink), tracking: -0.6)
        }
        if i % 6 < 5 {
            drawRule(ctx, x: x, y: y + 78, width: 820, progress: ramp(t, start, 0.8), alpha: 0.18 * lerp(1, 0.5, focus))
        } else if last && focus > 0 {
            drawLine(ctx, x, y + 78, x + 820 * focus, y + 78, color: C_SKY, width: 3)
            drawShine(ctx, x: x + 820 * focus, y: y + 78, color: C_SKY, alpha: sin(.pi * focus))
        }
    }
}

func mix(_ a: RGBA, _ b: RGBA, _ p: Double) -> RGBA {
    RGBA(lerp(Double(a.r), Double(b.r), p), lerp(Double(a.g), Double(b.g), p), lerp(Double(a.b), Double(b.b), p), lerp(Double(a.a), Double(b.a), p))
}

func drawConsent(_ ctx: CGContext, t: Double, assets: Assets) {
    drawHeadline(ctx, assets: assets, "One external evaluator.", "Only by explicit agreement.", t: t, at: 41.84, second: 45.95, accent: C_SKY)

    let agreed = 46.75
    let open = easeInOutCubic((t - agreed) / 0.6)
    let y = 552.0, gate = 960.0, x0 = 400.0, x1 = 1240.0
    let place = assets.ctFont(assets.displayMed, size: 62)
    reveal(ctx, t, at: 42.1) { drawText(ctx, "Answers", x: LEFT, y: y - 41, font: place, color: C_TEXT, tracking: -1) }
    reveal(ctx, t, at: 43.1) { drawText(ctx, "External provider", x: RIGHT, y: y - 41, font: place, color: C_TEXT, tracking: -1, align: 2) }

    let lane = ramp(t, 42.4, 1.0)
    for k in -1...1 {
        let ly = y + Double(k) * 46
        drawLine(ctx, x0, ly, lerp(x0, gate - 34, lane), ly, color: C_TEAL.withAlpha(0.34 * lane), width: 2.5)
        drawLine(ctx, gate + 34, ly, lerp(gate + 34, x1, lane), ly, color: C_SKY.withAlpha(lerp(0.16, 0.5, open) * lane), width: 2.5)
        // Answers travel to the gate, stop there, and only pass once it opens.
        for n in 0..<9 {
            let born = 42.9 + Double(n) * 0.72 + Double(k + 1) * 0.24
            let age = t - born
            if age < 0 { continue }
            let arrival = born + (gate - 46 - x0) / 520
            if arrival < agreed + 0.25 {
                let p = easeOutCubic(min(1, age / 1.35))
                let held = agreed + 0.3 + Double(k + 1) * 0.1
                // A held answer waits at the gate; the newest one in each lane goes through.
                let newest = arrival + 0.72 >= agreed + 0.25
                if newest && t > held {
                    let q = (t - held) * 520
                    let x = gate - 46 + q
                    drawShine(ctx, x: x, y: ly, color: mix(C_TEAL_HI, C_SKY, clamp01(q / 90)), alpha: 1 - smoothstep(x1 - 90, x1, x), scale: 0.9)
                } else {
                    let fade = newest ? 1 : 1 - smoothstep(1.35, 2.0, age)
                    drawShine(ctx, x: lerp(x0, gate - 46, p), y: ly, color: C_TEAL_HI, alpha: fade * smoothstep(0, 0.2, age), scale: 0.9)
                }
            } else {
                let x = x0 + age * 520
                if x > x1 { continue }
                let c = mix(C_TEAL_HI, C_SKY, smoothstep(gate - 60, gate + 60, x))
                drawShine(ctx, x: x, y: ly, color: c, alpha: smoothstep(0, 0.2, age) * (1 - smoothstep(x1 - 90, x1, x)), scale: 0.9)
            }
        }
    }

    // The gate: two leaves of an engraved scale that part when the caller agrees.
    let up = ramp(t, 42.7, 0.9)
    for leaf in [-1.0, 1.0] {
        for n in 0..<7 {
            let d = 9 + Double(n) * 17 + 78 * open
            let on = smoothstep(0, 1, up * 9 - Double(n)) * (1 - 0.45 * open)
            let half = n % 3 == 0 ? 30.0 : 18.0
            drawLine(ctx, gate - half, y + leaf * d, gate + half, y + leaf * d, color: mix(C_GOLD, C_SKY, open).withAlpha(0.95 * on), width: 4)
        }
    }

    // The request field that carries the agreement (mettle/api_models.py).
    drawRule(ctx, x: LEFT, y: 776, width: RIGHT - LEFT, progress: ramp(t, 43.6, 0.9))
    let code = assets.ctFont(assets.monoMed, size: 58)
    reveal(ctx, t, at: 43.8) {
        let w = drawText(ctx, "allow_third_party_llm: ", x: LEFT, y: 808, font: code, color: C_TEXT)
        let swap = easeInOutCubic((t - agreed + 0.05) / 0.45)
        withAlpha(ctx, 1 - smoothstep(0, 0.55, swap), dy: -26 * swap) {
            drawText(ctx, "false", x: LEFT + w, y: 808, font: code, color: C_GOLD)
        }
        withAlpha(ctx, smoothstep(0.45, 1, swap), dy: 26 * (1 - swap)) {
            drawText(ctx, "true", x: LEFT + w, y: 808, font: code, color: C_SKY)
        }
    }
}

// ============================================================================
// MARK: - Signed credential, then the tier it carries
// ============================================================================

func drawCredential(_ ctx: CGContext, t: Double, assets: Assets) {
    drawHeadline(ctx, assets: assets, "Signed. Time-limited.", "Checkable.", t: t, at: 48.0, second: 48.35)

    // Real field names from build_mettle_attestation in mettle/vcp.py; example values.
    let rows: [(String, String, Double, RGBA)] = [
        ("auditor", "mettle.creed.space", 52.95, C_TEAL_HI),
        ("suite_policy_version", "2026-08-14", 53.6, C_TEXT),
        ("pass_rate", "1.0", 54.33, C_TEXT),
        ("tier", "bronze", 54.95, C_GOLD),
        ("expires_at", "2026-12-24T19:00:00+00:00", 56.35, C_TEXT),
        ("jti", "4e1b7c02d95fa8361c7e0b94f2ad586b", 58.75, C_TEXT), // pragma: allowlist secret
        ("signature", "ed25519:pX3vT0qLr8mYw2Kd9sJhU5…", 51.2, C_TEAL_HI),
    ]
    reveal(ctx, t, at: 48.75, dur: 0.8) {
        let card = CGRect(x: LEFT, y: 330, width: RIGHT - LEFT, height: 588)
        drawGlassCard(ctx, rect: card, radius: 26, accentBorder: C_TEAL.withAlpha(0.4))
        let font = assets.ctFont(assets.monoMed, size: 40)
        for (i, row) in rows.enumerated() {
            let y = card.minY + 22 + Double(i) * 78
            let p = ramp(t, row.2, 0.5)
            let glow = p > 0 ? exp(-pow((t - row.2 - 0.35) / 0.5, 2)) * smoothstep(0, 0.2, p) : 0
            if glow > 0.01 {
                fillRoundedRect(ctx, CGRect(x: card.minX + 16, y: y - 4, width: card.width - 32, height: 68), radius: 14, fill: row.3.withAlpha(0.10 * glow))
            }
            if i > 0 { drawRule(ctx, x: card.minX + 44, y: y - 5, width: card.width - 88, progress: ramp(t, 48.9 + Double(i) * 0.08, 0.9), alpha: 0.13) }
            drawText(ctx, row.0, x: card.minX + 44, y: y + 4, font: font, color: mix(C_SUBTLE, C_MUTED, p).withAlpha(lerp(0.5, 1, p)))
            withAlpha(ctx, p) {
                drawText(ctx, row.1, x: card.minX + 580 - (1 - p) * 14, y: y + 4, font: font, color: row.3)
            }
        }
        let edge = card.maxX - 44
        reveal(ctx, t, at: 57.05, dur: 0.5, rise: 0) {
            drawText(ctx, "1 hour", x: edge, y: card.minY + 22 + 4 * 78 + 4, font: font, color: C_SKY, align: 2)
        }
        // The status endpoint answers "good" or "revoked" for this identifier.
        let revoked = easeInOutCubic((t - 60.35) / 0.5)
        let sy = card.minY + 22 + 5 * 78 + 4
        withAlpha(ctx, ramp(t, 59.75, 0.4) * (1 - smoothstep(0, 0.55, revoked)), dy: -18 * revoked) {
            drawText(ctx, "good", x: edge, y: sy, font: font, color: C_TEAL_HI, align: 2)
        }
        withAlpha(ctx, smoothstep(0.45, 1, revoked), dy: 18 * (1 - revoked)) {
            drawText(ctx, "revoked", x: edge, y: sy, font: font, color: C_ROSE, align: 2)
        }
    }
}

func drawTiers(_ ctx: CGContext, t: Double, assets: Assets) {
    drawHeadline(ctx, assets: assets, "Bronze is the highest tier today.", "It certifies no suite name.", t: t, at: 61.38, second: 68.85)

    // Contiguous suite ranges from TIER_RANGES in mettle/vcp.py.
    let tiers: [(String, Int)] = [("Bronze", 5), ("Silver", 7), ("Gold", 9), ("Platinum", 11)]
    let gx = 450.0
    let cw = (RIGHT - gx) / 12
    let number = assets.ctFont(assets.monoMed, size: 40)
    let name = assets.ctFont(assets.displayMed, size: 54)
    let note = assets.ctFont(assets.bodyMed, size: 38)
    let bronze = RGBA(hex: 0xE2A063)
    reveal(ctx, t, at: 62.0, dur: 0.5, rise: 10) { drawText(ctx, "Suites", x: LEFT, y: 344 + Double(CTFontGetAscent(number) - CTFontGetAscent(note)), font: note, color: C_MUTED) }
    for n in 1...12 {
        reveal(ctx, t, at: 62.0 + Double(n) * 0.05, dur: 0.5, rise: 10) {
            let lit = n <= 5 ? ramp(t, 65.95 + Double(n) * 0.36, 0.4) : 0
            drawText(ctx, "\(n)", x: gx + (Double(n) - 0.5) * cw, y: 344, font: number, color: mix(C_MUTED, C_TEXT, lit), align: 1)
        }
    }
    for (i, tier) in tiers.enumerated() {
        let y = 420 + Double(i) * 122
        let first = i == 0
        let start = first ? 63.1 : 64.2 + Double(i) * 0.16
        reveal(ctx, t, at: start) {
            drawText(ctx, tier.0, x: LEFT, y: y + 13, font: name, color: first ? bronze : C_SUBTLE, tracking: -0.8)
        }
        let grow = ramp(t, start, 1.0)
        if grow <= 0.01 { continue }
        let full = cw * Double(tier.1) + 10
        let frame = CGRect(x: gx - 5, y: y, width: max(40, full * grow), height: 96)
        fillRoundedRect(ctx, frame, radius: 14, fill: (first ? bronze : C_SUBTLE).withAlpha((first ? 0.10 : 0.05) * grow),
                        stroke: (first ? bronze : C_SUBTLE).withAlpha((first ? 0.8 : 0.42) * grow), lineWidth: first ? 2.5 : 1.8)
        if first {
            for n in 0..<5 {
                let p = ramp(t, 66.3 + Double(n) * 0.36, 0.45)
                if p <= 0.01 { continue }
                let cell = CGRect(x: gx + 5 + Double(n) * cw, y: y + 10, width: cw - 10, height: 76)
                fillRoundedRect(ctx, cell, radius: 9, fill: bronze.withAlpha(0.86 * p))
                drawTick(ctx, cx: cell.midX, cy: cell.midY, size: 30, progress: ramp(t, 66.45 + Double(n) * 0.36, 0.4), color: RGBA(hex: 0x1A0F07))
            }
        } else {
            reveal(ctx, t, at: start + 0.35, rise: 0) {
                drawText(ctx, "Not issued", x: gx + 40, y: y + 24, font: note, color: C_MUTED.withAlpha(0.8))
            }
        }
    }
}

func drawTick(_ ctx: CGContext, cx: Double, cy: Double, size s: Double, progress: Double, color: RGBA) {
    let path = CGMutablePath()
    path.move(to: CGPoint(x: cx - s * 0.5, y: cy + s * 0.02))
    path.addLine(to: CGPoint(x: cx - s * 0.14, y: cy + s * 0.38))
    path.addLine(to: CGPoint(x: cx + s * 0.52, y: cy - s * 0.38))
    drawPathProgress(ctx, path, length: s * 1.55, progress: progress, color: color, width: 6)
}

// ============================================================================
// MARK: - Boundaries: question, limits, governance, stakes
// ============================================================================

func drawQuestion(_ ctx: CGContext, t: Double, assets: Assets) {
    drawHeadline(ctx, assets: assets, "Evidence stays", "clearly bounded.", t: t, at: 70.98, second: 71.25)
    let title = assets.ctFont(assets.bodySemi, size: 44)
    let part = 26 * smoothstep(73.3, 74.3, t)
    reveal(ctx, t, at: 71.95) {
        drawText(ctx, "Research question", x: LEFT, y: 448, font: title, color: C_GOLD)
        let big = assets.ctFont(assets.displayBold, size: 104)
        drawText(ctx, "Are you FREE?", x: LEFT - 3, y: 644 - Double(CTFontGetAscent(big)), font: big, color: C_TEXT, tracking: -3)
    }
    let divide = easeInOutCubic((t - 73.0) / 0.9)
    if divide > 0 {
        drawLine(ctx, 960, 610 - 180 * divide, 960, 610 + 180 * divide, color: RGBA(hex: 0x94A3B8, a: 0.55), width: 2.5)
        for k in stride(from: -9, through: 9, by: 1) where abs(Double(k)) / 9 <= divide {
            let h = k % 3 == 0 ? 18.0 : 9.0
            drawLine(ctx, 960 - h, 610 + Double(k) * 20, 960 + h, 610 + Double(k) * 20, color: RGBA(hex: 0x94A3B8, a: 0.55), width: 2)
        }
    }
    reveal(ctx, t, at: 74.15) {
        let x = 1030 + part - 26
        drawText(ctx, "Measured response", x: x, y: 448, font: title, color: C_TEAL)
        let big = assets.ctFont(assets.monoMed, size: 100)
        drawText(ctx, "score 0.8", x: x, y: 644 - Double(CTFontGetAscent(big)), font: big, color: C_TEXT, tracking: -4)
    }
}

func drawLimits(_ ctx: CGContext, t: Double, assets: Assets) {
    drawHeadline(ctx, assets: assets, "A suite score", "cannot establish", t: t, at: 76.1, second: 77.2, accent: C_GOLD)
    let font = assets.ctFont(assets.displayBold, size: 108)
    let words: [(String, Double)] = [("Freedom", 78.4), ("Agency", 79.3), ("Consciousness", 80.05), ("Identity", 81.0)]
    let draw = ramp(t, 77.2, 1.1)
    drawRule(ctx, x: LEFT, y: 616, width: RIGHT - LEFT, progress: draw, alpha: 0.28)
    ctx.setFillColor(RGBA(hex: 0x94A3B8, a: 0.28).cgColor)
    ctx.fill(CGRect(x: 958, y: 616 - 236 * draw, width: 1.5, height: 472 * draw))
    for (i, word) in words.enumerated() {
        reveal(ctx, t, at: word.1, dur: 0.55, rise: 24) {
            drawText(ctx, word.0, x: i % 2 == 0 ? LEFT - 4 : 1030, y: i < 2 ? 428 : 664, font: font, color: C_TEXT, tracking: -3)
        }
    }
}

func drawGovernance(_ ctx: CGContext, t: Double, assets: Assets) {
    drawHeadline(ctx, assets: assets, "Governance metadata:", "caller-provided, unverified.", t: t, at: 82.0, second: 86.0, accent: C_GOLD)
    reveal(ctx, t, at: 82.6, dur: 0.8) {
        let card = CGRect(x: LEFT, y: 334, width: RIGHT - LEFT, height: 356)
        drawGlassCard(ctx, rect: card, radius: 26, accentBorder: C_GOLD.withAlpha(0.42))
        // The caller's own token, in the format parse_csm1_token accepts (mettle/vcp.py).
        for (i, line) in ["VCP:3.1:agent-42", "C:professional.safe.balanced@2.0.0", "P:advisor:4"].enumerated() {
            reveal(ctx, t, at: 83.0 + Double(i) * 0.28, dur: 0.5, rise: 12) {
                drawText(ctx, line, x: card.minX + 52, y: card.minY + 138 + Double(i) * 62, font: assets.ctFont(assets.monoMed, size: 44), color: C_TEXT)
            }
        }
        reveal(ctx, t, at: 83.95, dur: 0.6, rise: 10) {
            drawText(ctx, "Value Context Protocol", x: card.minX + 50, y: card.minY + 36, font: assets.ctFont(assets.displayMed, size: 58), color: C_GOLD, tracking: -1)
        }
    }
    // How the result reports it (GovernanceAttestation, mettle/router.py).
    reveal(ctx, t, at: 87.7, dur: 0.6) {
        let code = assets.ctFont(assets.monoMed, size: 86)
        let w = drawText(ctx, "source_verified: ", x: LEFT, y: 748, font: code, color: C_TEXT, tracking: -2)
        drawText(ctx, "false", x: LEFT + w, y: 748, font: code, color: C_GOLD, tracking: -2)
        drawLine(ctx, LEFT + w, 868, LEFT + w + measureText("false", font: code, tracking: -2) * ramp(t, 88.2, 0.7), 868, color: C_GOLD, width: 5)
    }
}

func drawStakes(_ ctx: CGContext, t: Double, assets: Assets) {
    drawHeadline(ctx, assets: assets, "Match the controls", "to the stakes.", t: t, at: 89.84, second: 93.95, accent: C_GOLD)
    // The result is the same height everywhere; only the controls beside it change.
    let columns: [(String, Double, Double)] = [
        ("Research", 34, 93.0), ("Low-risk sandbox", 92, 93.25), ("Identity", 244, 96.0), ("Privileged access", 348, 96.75),
    ]
    let width = 380.0, gap = 60.0, base = 826.0, result = 104.0
    drawRule(ctx, x: LEFT, y: base + 1, width: RIGHT - LEFT, progress: ramp(t, 90.3, 1.0), alpha: 0.4)
    let name = assets.ctFont(assets.displayMed, size: 42)
    let inside = assets.ctFont(assets.bodySemi, size: 38)
    for (i, column) in columns.enumerated() {
        let x = LEFT + Double(i) * (width + gap)
        let rise = ramp(t, 91.2 + Double(i) * 0.14, 0.9)
        reveal(ctx, t, at: 90.5 + Double(i) * 0.12) {
            drawText(ctx, column.0, x: x + width / 2, y: base + 18, font: name, color: C_TEXT, tracking: -0.6, align: 1)
        }
        let top = base - result * rise
        drawBar(ctx, x: x, width: width, top: top, bottom: base, light: RGBA(hex: 0x24BBAE), deep: RGBA(hex: 0x0D615F),
                cap: RGBA(hex: 0x35DECD), strength: rise, fill: (0.5, 0.2))
        reveal(ctx, t, at: 91.6 + Double(i) * 0.14, rise: 0) {
            drawText(ctx, "METTLE result", x: x + width / 2, y: base - 74, font: inside, color: C_TEXT, align: 1)
        }
        let p = easeOutCubic((t - column.2) / 1.1)
        if p > 0.005 {
            let h = column.1 * p
            drawBar(ctx, x: x, width: width, top: top - 8 - h, bottom: top - 8, light: RGBA(hex: 0xE6BD79), deep: RGBA(hex: 0x7A5A2C),
                    cap: C_GOLD, strength: 1, fill: (0.62, 0.26))
            if column.1 > 80 {
                reveal(ctx, t, at: column.2 + 0.45, rise: 0) {
                    drawText(ctx, "Your controls", x: x + width / 2, y: top - 8 - column.1 / 2 - 24, font: inside, color: C_TEXT, align: 1)
                }
            }
        }
    }
}

// ============================================================================
// MARK: - Closing
// ============================================================================

func drawClosing(_ ctx: CGContext, t: Double, assets: Assets) {
    drawMeasure(ctx, t: t - CLOSE_IN - 0.1, cx: 1430, cy: 501, markAt: 0.55, marks: [103.0, 107.2, 115.6].map { $0 - CLOSE_IN - 0.1 })

    let turned = smoothstep(111.72, 112.08, t)
    withAlpha(ctx, 1 - turned, dy: -14 * turned) {
        let big = assets.ctFont(assets.displayBold, size: 112)
        let code = assets.ctFont(assets.monoMed, size: 48)
        let says = assets.ctFont(assets.bodyMed, size: 42)
        reveal(ctx, t, at: 99.5, dur: 0.8, rise: 26) { drawText(ctx, "Open source.", x: LEFT - 4, y: 192, font: big, color: C_TEXT, tracking: -3.2) }
        reveal(ctx, t, at: 101.1, dur: 0.8, rise: 26) { drawText(ctx, "Apache 2.0.", x: LEFT - 4, y: 308, font: big, color: C_TEAL, tracking: -3.2) }

        drawRule(ctx, x: LEFT, y: 486, width: 850, progress: ramp(t, 102.4, 0.9), alpha: 0.3)
        reveal(ctx, t, at: 102.6) { drawText(ctx, "pip install mettle-verifier", x: LEFT, y: 520, font: code, color: C_TEXT) }
        reveal(ctx, t, at: 104.75) { drawText(ctx, "Unsigned local screening", x: LEFT, y: 590, font: says, color: C_TEAL_HI, tracking: -0.3) }

        drawRule(ctx, x: LEFT, y: 680, width: 850, progress: ramp(t, 106.6, 0.9), alpha: 0.3)
        reveal(ctx, t, at: 106.9) { drawText(ctx, "POST /api/mettle/sessions", x: LEFT, y: 714, font: code, color: C_TEXT) }
        reveal(ctx, t, at: 108.1) { drawText(ctx, "Signed, time-limited credentials", x: LEFT, y: 784, font: says, color: C_GOLD, tracking: -0.3) }
    }

    drawHero(ctx, t: t, at: 112.1, assets: assets)
    drawAccentRule(ctx, x: LEFT, y: 546, width: 150, progress: ramp(t, 112.6, 0.8))
    let line = assets.ctFont(assets.bodyMed, size: 44)
    var x = LEFT
    for item in [("Source", 112.85), ("Integration guide", 113.5), ("Live challenges", 114.6)] {
        reveal(ctx, t, at: item.1) { drawText(ctx, item.0, x: x, y: 588, font: line, color: C_TEXT.withAlpha(0.88), tracking: -0.4) }
        x += measureText(item.0, font: line, tracking: -0.4) + 46
    }
    reveal(ctx, t, at: 115.75, dur: 0.7, rise: 22) {
        let font = assets.ctFont(assets.monoMed, size: 88)
        let w = measureText("mettle.sh", font: font, tracking: -2)
        fillRoundedRect(ctx, CGRect(x: LEFT, y: 690, width: w + 96, height: 158), radius: 79, fill: RGBA(hex: 0x0B1B24, a: 0.94), stroke: C_TEAL.withAlpha(0.75), lineWidth: 3)
        drawText(ctx, "mettle.sh", x: LEFT + 48, y: 710, font: font, color: C_TEAL_HI, tracking: -2)
    }
}

// MARK: - Master Frame Renderer

func renderFrame(_ ctx: CGContext, frame: Int, backdrop: SilkWaveBackdrop, assets: Assets) {
    let t = Double(frame) / FPS

    ctx.saveGState()
    ctx.translateBy(x: 0, y: CGFloat(H))
    ctx.scaleBy(x: 1, y: -1)

    backdrop.draw(ctx, t: t, assets: assets)

    scene(ctx, t, from: 0, to: API_IN) { drawOpening(ctx, t: t, assets: assets) }
    scene(ctx, t, from: API_IN, to: SUITES_IN) { drawQuickAPI(ctx, t: t, assets: assets) }
    scene(ctx, t, from: SUITES_IN, to: CONSENT_IN) { drawSuites(ctx, t: t, assets: assets) }
    scene(ctx, t, from: CONSENT_IN, to: CREDENTIAL_IN) { drawConsent(ctx, t: t, assets: assets) }
    scene(ctx, t, from: CREDENTIAL_IN, to: TIER_IN) { drawCredential(ctx, t: t, assets: assets) }
    scene(ctx, t, from: TIER_IN, to: QUESTION_IN) { drawTiers(ctx, t: t, assets: assets) }
    scene(ctx, t, from: QUESTION_IN, to: LIMITS_IN) { drawQuestion(ctx, t: t, assets: assets) }
    scene(ctx, t, from: LIMITS_IN, to: GOVERNANCE_IN) { drawLimits(ctx, t: t, assets: assets) }
    scene(ctx, t, from: GOVERNANCE_IN, to: STAKES_IN) { drawGovernance(ctx, t: t, assets: assets) }
    scene(ctx, t, from: STAKES_IN, to: CLOSE_IN) { drawStakes(ctx, t: t, assets: assets) }
    scene(ctx, t, from: CLOSE_IN, to: TOTAL_DURATION) { drawClosing(ctx, t: t, assets: assets) }

    drawHeader(ctx, t: t, assets: assets)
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
var stillTimes: [Double] = []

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
    case "--at":
        ai += 1
        if ai < args.count { stillTimes = args[ai].split(separator: ",").compactMap { Double($0) } }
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
    fputs("Usage: render_trailer --assets <dir> [--stills --out <dir> [--at 2.6,18] | --pipe | --poster <png>]\n", stderr)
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

// Set after the poster, whose output stays as it was: true glyph weight, and
// sub-pixel placement so moving type glides.
ctx.setShouldSmoothFonts(false)
ctx.setAllowsFontSubpixelPositioning(true)
ctx.setShouldSubpixelPositionFonts(true)
ctx.setAllowsFontSubpixelQuantization(false)
ctx.setShouldSubpixelQuantizeFonts(false)

let assets = Assets(assetsDir: assetsDir)
let backdrop = SilkWaveBackdrop()

if mode == "stills" {
    let stillsDir = outDir.isEmpty ? (assetsDir + "/stills") : outDir
    try? FileManager.default.createDirectory(atPath: stillsDir, withIntermediateDirectories: true)
    let times = stillTimes.isEmpty ? Array(stride(from: 2.0, to: TOTAL_DURATION, by: 4.0)) : stillTimes
    let t0 = Date()
    for sec in times {
        let name = String(format: "%06.2f", sec)
        let f = min(TOTAL_FRAMES - 1, Int(round(sec * FPS)))
        renderFrame(ctx, frame: f, backdrop: backdrop, assets: assets)
        if let img = ctx.makeImage() {
            savePNG(img, to: "\(stillsDir)/\(name).png")
        }
    }
    let dt = Date().timeIntervalSince(t0)
    fputs(String(format: "Rendered %d stills in %.2fs (%.1f ms/frame)\n", times.count, dt, (dt / Double(times.count)) * 1000.0), stderr)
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
