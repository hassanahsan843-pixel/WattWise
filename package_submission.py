"""
package_submission.py - Creates the single standalone ZIP file for Google Classroom submission,
strictly following all course guidelines and rubric requirements.
"""

import zipfile
from pathlib import Path

def package_project(output_zip: str = "WattWise_AI_Final_Submission.zip"):
    root_dir = Path(".")
    zip_path = Path(output_zip)
    if zip_path.exists():
        zip_path.unlink()

    # Exclusions
    exclude_prefixes = {
        ".git",
        ".venv",
        ".pytest_cache",
        "__pycache__",
        ".ipynb_checkpoints",
        ".claude",
        "kaggle",
        "presentation_build",  # node tooling that generates the .pptx
        "node_modules",
    }

    # Superseded drafts. The final report is reports/WattWise_AI_Report.pdf and the
    # final slides are reports/WattWise_AI_Presentation.pptx; older versions are left out.
    exclude_files = {
        "reports/WattWise_AI_Report.md",
        "reports/WattWise_AI_Report.html",
        "reports/WattWise_AI_Report.docx",
        # old slide deck, replaced by reports/WattWise_AI_Presentation.pptx (+ .pdf)
        "reports/WattWise_AI_Slides.md",
        "reports/WattWise_AI_Slides.html",
        "reports/WattWise_AI_Slides.pdf",
    }

    file_count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for file in root_dir.rglob("*"):
            if not file.is_file():
                continue
            
            # Check exclusions
            parts = file.relative_to(root_dir).parts
            if any(p.startswith(tuple(exclude_prefixes)) for p in parts):
                continue
            if file.name == output_zip:
                continue
            if file.relative_to(root_dir).as_posix() in exclude_files:
                continue

            arcname = file.relative_to(root_dir).as_posix()
            zipf.write(file, arcname)
            file_count += 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Packaged {file_count} files into '{output_zip}' ({size_mb:.2f} MB)")
    return zip_path

if __name__ == "__main__":
    package_project()
