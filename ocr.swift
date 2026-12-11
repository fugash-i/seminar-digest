// 画像内の文字をApple Visionで読み取り, {パス: テキスト} のJSONを出力する(端末内で完結).
import Foundation
import Vision

var result: [String: String] = [:]
for path in CommandLine.arguments.dropFirst() {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["ja-JP", "en-US"]
    request.usesLanguageCorrection = true
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path))
    do {
        try handler.perform([request])
        let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        result[path] = lines.joined(separator: "\n")
    } catch {
        FileHandle.standardError.write("OCR failed: \(path)\n".data(using: .utf8)!)
        result[path] = ""
    }
}
let data = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
FileHandle.standardOutput.write(data)
