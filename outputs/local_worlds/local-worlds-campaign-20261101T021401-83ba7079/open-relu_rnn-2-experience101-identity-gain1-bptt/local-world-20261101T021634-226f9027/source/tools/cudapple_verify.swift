import Foundation
import Metal

let n = 257
let a = (0..<n).map { Float($0) * 0.25 - 8.0 }
let b = (0..<n).map { Float($0 % 13) * -0.125 }
let output = [Float](repeating: 0, count: n)

do {
    let runner = try MetalKernelRunner()
    let result: [Float] = try runner.executeKernel(
        inputs: [(data: a, type: Float.self), (data: b, type: Float.self),
                 (data: output, type: Float.self), (data: UInt32(n), type: UInt32.self)],
        outputType: Float.self)
    guard result.count == n else { throw NSError(domain: "verification", code: 1) }
    var maxError: Float = 0
    for i in 0..<n {
        let error = abs(result[i] - (a[i] + b[i]))
        guard result[i].isFinite && error <= 0.00001 else {
            fputs("FAIL: mismatch at element \(i)\n", stderr)
            exit(1)
        }
        maxError = max(maxError, error)
    }
    print("PASS: all \(n) CUDA-source vector-add outputs verified; max_error=\(maxError)")
} catch {
    fputs("FAIL: \(error)\n", stderr)
    exit(1)
}
