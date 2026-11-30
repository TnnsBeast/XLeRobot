// Shared pieces of the interface.

import SwiftUI

extension View {
    /// A rounded glass panel.
    func panel(padding: CGFloat = 18) -> some View {
        self.padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .glassEffect(.regular, in: .rect(cornerRadius: 20))
    }
}

struct PanelTitle: View {
    let title: String
    let symbol: String
    var trailing: AnyView? = nil

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: symbol).foregroundStyle(.secondary)
            Text(title).font(.headline)
            Spacer()
            trailing
        }
    }
}

struct Chip: View {
    let text: String
    let color: Color

    var body: some View {
        HStack(spacing: 5) {
            Circle().fill(color).frame(width: 7, height: 7)
            Text(text).font(.caption.weight(.medium))
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(color.opacity(0.14), in: Capsule())
    }
}

struct Note: View {
    let text: String
    var symbol = "info.circle"
    var color: Color = .secondary

    var body: some View {
        Label {
            Text(text).fixedSize(horizontal: false, vertical: true)
        } icon: {
            Image(systemName: symbol).foregroundStyle(color)
        }
        .font(.callout)
        .foregroundStyle(.secondary)
    }
}

struct ProblemBanner: View {
    let text: String

    var body: some View {
        Label {
            Text(text).fixedSize(horizontal: false, vertical: true)
        } icon: {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
        }
        .font(.callout)
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.orange.opacity(0.12), in: .rect(cornerRadius: 14))
    }
}

/// A numbered step on the Robot setup page.
struct Step<Content: View>: View {
    let number: Int
    let title: String
    @ViewBuilder let content: Content

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            Text("\(number)")
                .font(.headline.monospacedDigit())
                .frame(width: 30, height: 30)
                .background(Color.accentColor.opacity(0.18), in: Circle())
            VStack(alignment: .leading, spacing: 10) {
                Text(title).font(.headline)
                content
            }
            Spacer(minLength: 0)
        }
        .panel()
    }
}

/// The toast from the bridge, shown at the top of the window.
struct ToastView: View {
    let toast: Toast

    var body: some View {
        Label(toast.text, systemImage: toast.level == "warn" ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
            .font(.callout.weight(.medium))
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .glassEffect(.regular, in: .capsule)
            .foregroundStyle(toast.level == "warn" ? .orange : .primary)
    }
}

extension Double {
    var seconds: String {
        let total = Int(self.rounded())
        return total >= 60 ? "\(total / 60):\(String(format: "%02d", total % 60))" : "\(total) s"
    }
}
