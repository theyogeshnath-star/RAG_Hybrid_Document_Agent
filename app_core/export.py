from io import BytesIO
import json
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


class ExportManager:
    @staticmethod
    def text(conversation: dict, messages: list[dict]) -> bytes:
        lines = [conversation["title"], conversation["created_at"], ""]
        for message in messages:
            lines.append(f"{message['role'].upper()}: {message['content']}")
            if message.get("sources"):
                lines.append("Sources:")
                for source in message["sources"]:
                    lines.append(f"- {source.get('file_name')} — Page {source.get('page_number')}")
            lines.append("")
        return "\n".join(lines).encode("utf-8")

    @staticmethod
    def markdown(conversation: dict, messages: list[dict]) -> bytes:
        lines = [f"# {conversation['title']}", "", f"Created: {conversation['created_at']}", ""]
        for message in messages:
            lines.append(f"## {message['role'].title()}")
            lines.append(message["content"])
            if message.get("sources"):
                lines.append("")
                lines.append("### Sources")
                for source in message["sources"]:
                    lines.append(
                        f"- {source.get('file_name')} — Page {source.get('page_number')}"
                    )
            lines.append("")
        return "\n".join(lines).encode("utf-8")

    @staticmethod
    def json(conversation: dict, messages: list[dict]) -> bytes:
        payload = {"conversation": conversation, "messages": messages}
        return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")

    @staticmethod
    def pdf(conversation: dict, messages: list[dict]) -> bytes:
        buffer = BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=A4)
        width, height = A4
        y = height - 50
        pdf.setFont("Helvetica-Bold", 16)
        pdf.drawString(50, y, conversation["title"][:100])
        y -= 30
        pdf.setFont("Helvetica", 9)
        pdf.drawString(50, y, f"Created: {conversation['created_at']}")
        y -= 24
        for message in messages:
            pdf.setFont("Helvetica-Bold", 10)
            pdf.drawString(50, y, message["role"].upper())
            y -= 16
            pdf.setFont("Helvetica", 9)
            for line in str(message["content"]).splitlines() or [""]:
                for segment in [line[i:i + 105] for i in range(0, len(line), 105)] or [""]:
                    if y < 50:
                        pdf.showPage()
                        y = height - 50
                        pdf.setFont("Helvetica", 9)
                    pdf.drawString(50, y, segment)
                    y -= 12
            for source in message.get("sources", []):
                if y < 50:
                    pdf.showPage()
                    y = height - 50
                pdf.drawString(
                    50,
                    y,
                    f"- {source.get('file_name')} — Page {source.get('page_number')}",
                )
                y -= 12
            y -= 10
        pdf.save()
        return buffer.getvalue()
