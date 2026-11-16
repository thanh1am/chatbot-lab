import { useMemo } from "react";

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/**
 * Deliberately tiny markdown renderer: bold, inline code, fenced blocks,
 * headings and bullets. HTML is escaped before any tag is added, so model
 * output cannot inject markup.
 */
export default function MarkdownLite({ text }: { text: string }) {
  const html = useMemo(() => {
    let out = escapeHtml(text ?? "");

    out = out.replace(/```([\s\S]*?)```/g, (_match, code: string) => `<pre>${code.trim()}</pre>`);
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/^#### (.+)$/gm, "<h5>$1</h5>");
    out = out.replace(/^### (.+)$/gm, "<h4>$1</h4>");
    out = out.replace(/^## (.+)$/gm, "<h3>$1</h3>");
    out = out.replace(/^# (.+)$/gm, "<h3>$1</h3>");

    out = out.replace(/(?:^|\n)((?:[-*•] .+(?:\n|$))+)/g, (_match, block: string) => {
      const items = block
        .trim()
        .split("\n")
        .map((line) => `<li>${line.replace(/^[-*•]\s+/, "")}</li>`)
        .join("");
      return `\n<ul>${items}</ul>`;
    });

    out = out.replace(/(?:^|\n)((?:\d+\. .+(?:\n|$))+)/g, (_match, block: string) => {
      const items = block
        .trim()
        .split("\n")
        .map((line) => `<li>${line.replace(/^\d+\.\s+/, "")}</li>`)
        .join("");
      return `\n<ol>${items}</ol>`;
    });

    out = out.replace(/\n{2,}/g, "</p><p>");
    out = out.replace(/\n/g, "<br/>");
    return `<p>${out}</p>`;
  }, [text]);

  return <div className="md" dangerouslySetInnerHTML={{ __html: html }} />;
}
