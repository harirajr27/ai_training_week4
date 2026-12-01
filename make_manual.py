from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def build_pdf():
    c = canvas.Canvas("product_manual.pdf", pagesize=letter)
    pages = [
        "Page 1: CloudSync Enterprise Manual - Overview.\nCloudSync is a real-time file synchronization and team collaboration platform.",
        "Page 2: System Requirements.\nCloudSync supports Windows 10/11, macOS 13+, and Ubuntu 22.04 with at least 4 GB RAM.",
        "Page 3: Installation & Setup.\nDownload the installer from portal.cloudsync.io and sign in with your SSO credentials.",
        "Page 4: Workspace Permissions.\nAdmins can assign Viewer, Editor, or Billing Manager roles to any workspace member.",
        "Page 5: API Rate Limits.\nThe REST API allows 120 requests per minute on Starter and 600 requests per minute on Premium.",
        "Page 6: Backup & Retention.\nDeleted files are retained in the trash vault for 30 days on Starter and 90 days on Premium.",
        "Page 7: Security & Encryption.\nAll files in CloudSync are encrypted at rest using AES-256 and in transit using TLS 1.3. Two-factor authentication (2FA) is mandatory for Admin accounts.",
        "Page 8: Troubleshooting Error Codes.\nError 502 indicates a temporary gateway timeout; retry after 10 seconds or check status.cloudsync.io."
    ]
    for text in pages:
        y = 720
        for line in text.split("\n"):
            c.drawString(60, y, line)
            y -= 25
        c.showPage()
    c.save()
    print("Created product_manual.pdf (8 pages)")

if __name__ == "__main__":
    build_pdf()
