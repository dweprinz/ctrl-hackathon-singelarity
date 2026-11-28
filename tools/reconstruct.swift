import Darwin
import Foundation
import RealityKit

@main
struct Reconstruct {
    static func stop(_ message: String) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        exit(1)
    }

    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        if args == ["--check"] {
            print("Object Capture supported: \(PhotogrammetrySession.isSupported)")
            exit(PhotogrammetrySession.isSupported ? 0 : 1)
        }
        guard (3...4).contains(args.count), args.count == 3 || args[3] == "--mask" else {
            stop("Usage: reconstruct INPUT_PHOTOS NEW_OUTPUT_FOLDER preview|reduced|medium|full [--mask]\n       reconstruct --check")
        }
        guard PhotogrammetrySession.isSupported else {
            stop("Object Capture is unavailable. Run outside the sandbox with GPU access.")
        }
        let levels: [String: PhotogrammetrySession.Request.Detail] = [
            "preview": .preview, "reduced": .reduced, "medium": .medium, "full": .full,
        ]
        guard let detail = levels[args[2]] else { stop("Unknown detail level: \(args[2])") }
        let input = URL(fileURLWithPath: args[0], isDirectory: true).standardizedFileURL
        let output = URL(fileURLWithPath: args[1], isDirectory: true).standardizedFileURL
        let files = FileManager.default
        guard !files.fileExists(atPath: output.path) else {
            stop("Output already exists. Choose a new folder to preserve previous results.")
        }
        do {
            let images = try files.contentsOfDirectory(at: input, includingPropertiesForKeys: nil)
                .filter { ["heic", "heif", "jpg", "jpeg", "png", "tif", "tiff"].contains($0.pathExtension.lowercased()) }
            guard !images.isEmpty else { stop("No supported images in \(input.path)") }
            var config = PhotogrammetrySession.Configuration()
            config.featureSensitivity = .high
            config.sampleOrdering = .unordered
            // Keep the scene intact for walls; enable masking for isolated objects.
            config.isObjectMaskingEnabled = args.count == 4
            let session = try PhotogrammetrySession(input: input, configuration: config)
            try files.createDirectory(at: output, withIntermediateDirectories: true)
            let updates = session.outputs
            print("Reconstructing \(images.count) images at \(args[2]) detail into \(output.path)")
            try session.process(requests: [.modelFile(url: output, detail: detail)])
            var lastProgress = -1
            var completed = false
            for try await update in updates {
                switch update {
                case .requestProgress(_, let fraction):
                    let progress = Int(fraction * 100)
                    if progress / 10 != lastProgress / 10 || lastProgress == -1 {
                        print("Progress: \(progress)%")
                        lastProgress = progress
                    }
                case .requestComplete(_, let result):
                    print("Model written: \(result)")
                    completed = true
                case .processingComplete:
                    guard completed else { stop("Processing ended without a model.") }
                    print("Finished. Inspect the OBJ, materials, and textures in \(output.path)")
                    return
                case .requestError(_, let error):
                    stop("Reconstruction failed: \(error)")
                case .invalidSample(let id, let reason):
                    print("Invalid image \(id): \(reason)")
                case .skippedSample(let id):
                    print("Skipped image \(id)")
                case .automaticDownsampling:
                    print("Images downsampled to fit available resources.")
                case .processingCancelled:
                    stop("Reconstruction cancelled.")
                default:
                    break
                }
            }
            stop("Processing ended before completion.")
        } catch {
            stop("Error: \(error)")
        }
    }
}
