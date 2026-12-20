import CoreFoundation
import Foundation

public struct PlannerError: Error, CustomStringConvertible {
    public let description: String
    public init(_ message: String) { description = message }
}

public struct PlannerReply: Equatable, Sendable {
    public var mode: String
    public var directive: String
    public var until: String
    public var point: [Double]?
    public var complete: Bool
    public var latencyMs: Double

    public init(mode: String, directive: String, until: String = "",
                point: [Double]? = nil, complete: Bool = false, latencyMs: Double = 0) {
        self.mode = mode
        self.directive = directive
        self.until = until
        self.point = point
        self.complete = complete
        self.latencyMs = latencyMs
    }

    public var hint: String? {
        guard !complete else { return nil }
        let target = point.flatMap { $0.count == 2 ? (x: $0[0], y: $0[1]) : nil }
        return formatHint(nextStep: directive, target: target, until: until)
    }
}

/// The vision planner, as the control loop uses it.
public protocol PlannerService: AnyObject {
    func reset()
    func plan(frameJPEG: Data, objective: String, step: Int, desktop: String,
              cursorNorm: (x: Double, y: Double)?) async throws -> PlannerReply
}

/// Tracks when the motor has finished executing one planner directive.
///
/// Terminal clicks and shortcuts spend the directive immediately so the planner
/// sees the resulting UI change; plain character typing may continue across
/// consecutive chunks so words and URLs complete before re-planning.
public struct DirectiveBudget: Equatable, Sendable {
    public static let terminalKeys: Set<String> = mouseButtons.union([
        "enter", "esc", "tab", "pageup", "pagedown", "ctrl", "ctrlright", "alt", "altright",
    ])

    public var maxSteps: Int
    public var maxTypedChunks: Int
    public var maxDragSteps: Int
    public private(set) var steps = 0
    public private(set) var typedChunks = 0

    public init(maxSteps: Int = 6, maxTypedChunks: Int = 12, maxDragSteps: Int = 12) {
        self.maxSteps = maxSteps
        self.maxTypedChunks = maxTypedChunks
        self.maxDragSteps = maxDragSteps
    }

    public mutating func reset() {
        steps = 0
        typedChunks = 0
    }

    public mutating func step(action: Action, mode: ChunkMode) -> Bool {
        steps += 1
        if action.isNoop && thoughtSignalsDone(action.thought) { return true }
        if mode == .dragStart || mode == .dragContinue { return steps >= maxDragSteps }
        var pressed = Set<String>()
        for group in action.keys { pressed.formUnion(group) }
        if !pressed.isDisjoint(with: Self.terminalKeys) { return true }
        if !pressed.isEmpty {
            typedChunks += 1
            return typedChunks >= maxTypedChunks
        }
        return typedChunks > 0 || steps >= maxSteps
    }
}

/// HTTP client for an OpenAI-compatible vision chat completions endpoint.
///
/// Only the current user message includes a screenshot; prior turns are stored
/// as text-only tool exchanges so single-image vision servers work across long
/// episodes without accumulating images.
public final class PlannerClient: PlannerService {
    public static let defaultMaxTokens = 4096

    private static let systemPrompt = [
        "You steer the OpenSkydive fast mouse+keyboard motor on a live desktop.",
        "Inspect the screenshot and the objective, then call the `handoff` tool once with the next concrete, single-step physical directive.",
        "- Use `mode=\"ACT\"` for the next action, with normalized `point: [x, y]` in [0.0, 1.0] when clicking or targeting a control.",
        "- Use `mode=\"DONE_QUIET\"` with `complete=true` once the objective is visibly finished on screen; put a short summary in `directive`.",
        "- Refer to the left mouse button as LB. Keep directives short and observable.",
        "- Only perform actions needed for the user's objective.",
    ].joined(separator: "\n")

    private static let handoffTool: [String: Any] = [
        "type": "function",
        "function": [
            "name": "handoff",
            "description": "Emit the next single-step directive for the motor, or finish with DONE_QUIET.",
            "parameters": [
                "type": "object",
                "properties": [
                    "mode": ["type": "string", "enum": ["ACT", "DONE_QUIET"]],
                    "directive": ["type": "string"],
                    "until": ["type": "string"],
                    "point": [
                        "type": ["array", "null"],
                        "items": ["type": "number"],
                        "minItems": 2,
                        "maxItems": 2,
                    ],
                    "complete": ["type": "boolean"],
                ],
                "required": ["mode", "directive"],
            ],
        ],
    ]

    public let endpointURL: URL
    public let model: String
    public let maxTokens: Int
    private let apiKey: String
    private let maxHistoryTurns: Int
    private let session: URLSession
    private let lock = NSLock()
    private var turn = 0
    private var history: [[String: Any]] = []
    private var notes: [String] = []

    public static func chatCompletionsURL(from raw: String) -> URL? {
        var trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while trimmed.hasSuffix("/") { trimmed.removeLast() }
        guard var comps = URLComponents(string: trimmed),
              let scheme = comps.scheme?.lowercased(),
              ["http", "https"].contains(scheme),
              let host = comps.host, !host.isEmpty else {
            return nil
        }
        var path = comps.path
        while path.hasSuffix("/") { path.removeLast() }
        if path.hasSuffix("/chat/completions") {
            comps.path = path
        } else if path.isEmpty {
            comps.path = "/v1/chat/completions"
        } else {
            comps.path = path + "/chat/completions"
        }
        comps.fragment = nil
        return comps.url
    }

    public static func parseHandoff(_ args: Any) throws -> PlannerReply {
        guard let dict = args as? [String: Any] else {
            throw PlannerError("handoff payload must be an object")
        }
        guard let mode = dict["mode"] as? String, mode == "ACT" || mode == "DONE_QUIET" else {
            throw PlannerError("invalid handoff mode")
        }
        if let rawComplete = dict["complete"], !(rawComplete is NSNull) {
            guard let num = rawComplete as? NSNumber, CFGetTypeID(num) == CFBooleanGetTypeID() else {
                throw PlannerError("handoff complete must be a boolean")
            }
            let flag = num.boolValue
            if mode == "DONE_QUIET" && !flag {
                throw PlannerError("DONE_QUIET cannot have complete=false")
            }
            if mode == "ACT" && flag {
                throw PlannerError("ACT cannot have complete=true")
            }
        }
        let complete = mode == "DONE_QUIET"

        guard let rawDirective = dict["directive"] as? String else {
            throw PlannerError("handoff directive must be a string")
        }
        let directive = rawDirective.trimmingCharacters(in: .whitespacesAndNewlines)
        if mode == "ACT" && directive.isEmpty {
            throw PlannerError("ACT handoff requires a non-empty directive")
        }

        var until = ""
        if let rawUntil = dict["until"], !(rawUntil is NSNull) {
            guard let str = rawUntil as? String else {
                throw PlannerError("handoff until must be a string")
            }
            until = str.trimmingCharacters(in: .whitespacesAndNewlines)
        }

        var point: [Double]?
        if let rawPoint = dict["point"], !(rawPoint is NSNull) {
            if mode == "DONE_QUIET" {
                throw PlannerError("DONE_QUIET handoff must not include point")
            }
            guard let pair = rawPoint as? [Any], pair.count == 2 else {
                throw PlannerError("handoff point must be a [x, y] pair in [0, 1]")
            }
            var coords: [Double] = []
            for item in pair {
                guard let num = item as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else {
                    throw PlannerError("handoff point coordinates must be numbers")
                }
                let value = num.doubleValue
                guard value.isFinite, value >= 0, value <= 1 else {
                    throw PlannerError("handoff point coordinate out of [0, 1]")
                }
                coords.append(value)
            }
            point = coords
        }

        return PlannerReply(mode: mode, directive: directive, until: until, point: point, complete: complete)
    }

    public init?(urlString: String, model: String, apiKey: String = "",
                 maxTokens: Int = PlannerClient.defaultMaxTokens, maxHistoryTurns: Int = 6) {
        let cleanModel = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = Self.chatCompletionsURL(from: urlString), !cleanModel.isEmpty else {
            return nil
        }
        endpointURL = url
        self.model = cleanModel
        self.apiKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        self.maxTokens = max(256, maxTokens)
        self.maxHistoryTurns = max(1, maxHistoryTurns)
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 45
        config.httpMaximumConnectionsPerHost = 1
        session = URLSession(configuration: config)
    }

    public func reset() {
        lock.lock()
        turn = 0
        history = []
        notes = []
        lock.unlock()
    }

    private func post(_ payload: [String: Any], timeout: TimeInterval) async throws -> (Data, Double) {
        var req = URLRequest(url: endpointURL)
        req.httpMethod = "POST"
        req.timeoutInterval = timeout
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !apiKey.isEmpty {
            req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let started = Date()
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: req)
        } catch {
            throw PlannerError("cannot reach the planner at \(endpointURL.absoluteString): \(error.localizedDescription)")
        }
        let latencyMs = Date().timeIntervalSince(started) * 1000
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw PlannerError("planner returned HTTP \(code)")
        }
        return (data, latencyMs)
    }

    /// Send a minimal text ping and return round-trip latency in ms.
    public func check() async throws -> Double {
        let payload: [String: Any] = [
            "model": model,
            "messages": [["role": "user", "content": "ping"]],
            "max_tokens": 16,
            "stream": false,
        ]
        let (data, latencyMs) = try await post(payload, timeout: 15)
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let choices = obj["choices"] as? [[String: Any]], !choices.isEmpty else {
            throw PlannerError("unexpected response from the planner")
        }
        return latencyMs
    }

    private static func extractHandoffArgs(from message: [String: Any]) throws -> [String: Any] {
        if let toolCalls = message["tool_calls"] as? [[String: Any]],
           let first = toolCalls.first,
           let fn = first["function"] as? [String: Any] {
            if let dict = fn["arguments"] as? [String: Any] {
                return dict
            }
            if let text = fn["arguments"] as? String,
               let obj = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any] {
                return obj
            }
            throw PlannerError("planner returned an unreadable tool call")
        }
        if let content = message["content"] as? String {
            var text = content.trimmingCharacters(in: .whitespacesAndNewlines)
            if text.hasPrefix("```") {
                if let nl = text.firstIndex(of: "\n") {
                    text = String(text[text.index(after: nl)...])
                }
                if text.hasSuffix("```") {
                    text = String(text.dropLast(3))
                }
                text = text.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if text.hasPrefix("{"),
               let obj = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any] {
                return obj
            }
        }
        throw PlannerError("planner reply did not contain a handoff tool call")
    }

    private func nextTurnSnapshot() -> (turn: Int, history: [[String: Any]], notes: [String]) {
        lock.lock(); defer { lock.unlock() }
        turn += 1
        return (turn, history, notes)
    }

    private func recordTurn(turn: Int, userText: String, callID: String, argsJSON: String, reply: PlannerReply) {
        lock.lock(); defer { lock.unlock() }
        if !reply.directive.isEmpty {
            notes.append("t\(turn):\(reply.directive.prefix(90))")
        }
        history.append(["role": "user", "content": userText])
        history.append([
            "role": "assistant",
            "content": "",
            "tool_calls": [[
                "id": callID,
                "type": "function",
                "function": ["name": "handoff", "arguments": argsJSON],
            ]],
        ])
        history.append([
            "role": "tool",
            "tool_call_id": callID,
            "content": "handoff accepted turn=\(turn) mode=\(reply.mode)",
        ])
        let limit = maxHistoryTurns * 3
        if history.count > limit { history.removeFirst(history.count - limit) }
    }

    public func plan(frameJPEG: Data, objective: String, step: Int, desktop: String,
                     cursorNorm: (x: Double, y: Double)?) async throws -> PlannerReply {
        let state = nextTurnSnapshot()
        let cursorText = cursorNorm.map { String(format: "[%.3f, %.3f]", $0.x, $0.y) } ?? "unknown"
        let recent = state.notes.isEmpty ? "(none yet)" : state.notes.suffix(4).joined(separator: " | ")
        let userText = [
            "Turn \(state.turn) (motor_step=\(step), desktop=\(desktop), cursor=\(cursorText))",
            "Objective: \(objective)",
            "Recent directives: \(recent)",
            "Inspect the screenshot and call `handoff` once.",
        ].joined(separator: "\n")

        var messages: [[String: Any]] = [["role": "system", "content": Self.systemPrompt]]
        messages.append(contentsOf: state.history)
        messages.append([
            "role": "user",
            "content": [
                ["type": "image_url", "image_url": ["url": "data:image/jpeg;base64," + frameJPEG.base64EncodedString()]],
                ["type": "text", "text": userText],
            ],
        ])

        let payload: [String: Any] = [
            "model": model,
            "messages": messages,
            "tools": [Self.handoffTool],
            "max_tokens": maxTokens,
            "temperature": 0.2,
            "stream": false,
        ]
        let (data, latencyMs) = try await post(payload, timeout: 45)
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let choices = obj["choices"] as? [[String: Any]],
              let message = choices.first?["message"] as? [String: Any] else {
            throw PlannerError("unexpected response from the planner")
        }

        let rawArgs = try Self.extractHandoffArgs(from: message)
        var reply = try Self.parseHandoff(rawArgs)
        reply.latencyMs = latencyMs

        var callID = "call_\(state.turn)"
        if let toolCalls = message["tool_calls"] as? [[String: Any]],
           let firstID = toolCalls.first?["id"] as? String, !firstID.isEmpty {
            callID = firstID
        }
        let argsJSON = (try? JSONSerialization.data(withJSONObject: rawArgs))
            .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        recordTurn(turn: state.turn, userText: userText, callID: callID, argsJSON: argsJSON, reply: reply)
        return reply
    }
}
