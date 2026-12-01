"""One-time script: create sample PDFs used by integration tests and the live demo.

Usage:
    uv run python scripts/create_samples.py
"""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF


def create_sample_scanned() -> None:
    """Create data/samples/sample_scanned.pdf — 2 pages, each with a single digit.

    Each page contains fewer than 10 characters, so PDFLoader will trigger OCR
    when this file is loaded for real (or in tests that don't mock _ocr_page).
    """
    out_dir = Path("data/samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "sample_scanned.pdf"
    doc = fitz.open()
    for i in range(2):
        page = doc.new_page()
        # Insert a single digit: "1" on page 0, "2" on page 1
        page.insert_text((50, 100), str(i + 1), fontsize=12)
    doc.save(str(out_path))
    doc.close()

    print(f"Created {out_path}  ({out_path.stat().st_size} bytes, 2 pages)")


def create_sample_contract() -> None:
    """Create data/samples/sample_contract.pdf — 5 pages of realistic legal clauses.

    The contract contains identifiable clause text (termination, liability,
    confidentiality, governing law) so the Legal App Pack's LLM can extract and
    cite them by page number during the Gate 2 integration test.
    """
    out_dir = Path("data/samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "sample_contract.pdf"

    pages_content = [
        # Page 1 — Parties / Recitals
        (
            "SERVICE AGREEMENT\n\n"
            "This Service Agreement (\"Agreement\") is entered into as of January 1, 2025,\n"
            "between Acme Corporation, a Delaware corporation (\"Service Provider\"),\n"
            "and Beta Industries LLC, a California limited liability company (\"Client\").\n\n"
            "RECITALS\n\n"
            "WHEREAS, Service Provider wishes to provide software development services;\n"
            "WHEREAS, Client wishes to engage Service Provider for such services;\n"
            "NOW, THEREFORE, in consideration of the mutual covenants herein, the parties\n"
            "agree as follows:"
        ),
        # Page 2 — Termination
        (
            "ARTICLE 2 - TERMINATION\n\n"
            "2.1 Termination for Convenience. Either party may terminate this Agreement\n"
            "upon thirty (30) days prior written notice to the other party.\n\n"
            "2.2 Termination for Cause. Either party may immediately terminate this\n"
            "Agreement upon written notice if the other party materially breaches this\n"
            "Agreement and fails to cure such breach within fifteen (15) days after\n"
            "receiving written notice of such breach.\n\n"
            "2.3 Effect of Termination. Upon termination, Client shall pay all fees\n"
            "for services rendered through the effective date of termination."
        ),
        # Page 3 — Limitation of Liability
        (
            "ARTICLE 3 - LIMITATION OF LIABILITY\n\n"
            "3.1 Cap on Liability. IN NO EVENT SHALL EITHER PARTY'S TOTAL LIABILITY\n"
            "UNDER THIS AGREEMENT EXCEED THE FEES PAID BY CLIENT IN THE THREE (3)\n"
            "MONTHS PRECEDING THE CLAIM.\n\n"
            "3.2 Exclusion of Consequential Damages. NEITHER PARTY SHALL BE LIABLE\n"
            "FOR ANY INDIRECT, INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES.\n\n"
            "3.3 Indemnification. Each party shall indemnify and hold harmless the\n"
            "other party from claims arising from its own gross negligence or wilful\n"
            "misconduct."
        ),
        # Page 4 — Confidentiality
        (
            "ARTICLE 4 - CONFIDENTIALITY\n\n"
            "4.1 Confidential Information. Each party may disclose Confidential\n"
            "Information to the other party. 'Confidential Information' means any\n"
            "non-public information designated as confidential or reasonably understood\n"
            "to be confidential given the nature of the information.\n\n"
            "4.2 Non-Disclosure. Each party agrees to: (a) hold all Confidential\n"
            "Information in strict confidence; (b) not disclose Confidential Information\n"
            "to third parties without prior written consent; (c) use Confidential\n"
            "Information solely for the purposes of this Agreement.\n\n"
            "4.3 Duration. Confidentiality obligations survive termination for three (3) years."
        ),
        # Page 5 — Payment Terms & Governing Law
        (
            "ARTICLE 5 - PAYMENT TERMS\n\n"
            "5.1 Fees. Client shall pay Service Provider USD 10,000 per month.\n"
            "Payment is due within thirty (30) days of invoice date.\n\n"
            "5.2 Late Payment. Overdue amounts accrue interest at 1.5% per month.\n\n"
            "ARTICLE 6 - GOVERNING LAW\n\n"
            "6.1 Jurisdiction. This Agreement shall be governed by and construed in\n"
            "accordance with the laws of the State of Delaware, without regard to\n"
            "conflict of law principles.\n\n"
            "6.2 Dispute Resolution. Any disputes shall be resolved by binding\n"
            "arbitration in Wilmington, Delaware under AAA Commercial Rules."
        ),
    ]

    doc = fitz.open()
    for text in pages_content:
        page = doc.new_page()
        rect = fitz.Rect(50, 50, 550, 750)
        page.insert_textbox(rect, text, fontsize=11, align=0)
    doc.save(str(out_path))
    doc.close()

    print(f"Created {out_path}  ({out_path.stat().st_size} bytes, {len(pages_content)} pages)")


if __name__ == "__main__":
    create_sample_scanned()
    create_sample_contract()
