# src/ingestion/gdrive_loader.py
from __future__ import annotations

import os
from typing import List, Optional


def _ensure_gdown():
    try:
        import gdown  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "Missing dependency: gdown. Install with `pip install gdown`.\n"
            "This Drive downloader works for publicly shared files/folders."
        ) from e


def download_gdrive_pdfs(
    *,
    folder_id: Optional[str] = None,
    file_ids: Optional[List[str]] = None,
    out_dir: str = "./data/gdrive"
) -> List[str]:
    """
    Download PDFs from Google Drive into `out_dir` using `gdown`.

    - `folder_id`: a Drive folder ID (must be publicly accessible or shared 'anyone with the link')
    - `file_ids`: explicit list of Drive file IDs
    Returns a list of local file paths that were downloaded.
    """
    _ensure_gdown()
    import gdown

    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []

    # 1) Folder download (recursively fetches files; we'll keep PDFs only)
    if folder_id:
        url = f"https://drive.google.com/drive/folders/{folder_id}"
        # remaining_ok=True lets it skip existing files gracefully
        gdown.download_folder(url=url, output=out_dir, quiet=True, use_cookies=False, remaining_ok=True)

    # 2) Explicit files
    if file_ids:
        for fid in file_ids:
            url = f"https://drive.google.com/uc?id={fid}"
            path = gdown.download(url=url, output=out_dir, quiet=True, fuzzy=True)
            if path and os.path.exists(path):
                # If the server returned a name without extension, keep as-is; otherwise enforce .pdf filter later
                pass

    # Collect only PDFs actually present
    for root, _, files in os.walk(out_dir):
        for name in files:
            if name.lower().endswith(".pdf"):
                saved.append(os.path.join(root, name))

    return sorted(saved)


def load_gdrive_pdfs(
    *,
    folder_id: Optional[str] = None,
    file_ids: Optional[List[str]] = None,
    out_dir: str = "./data/gdrive"
):
    """
    Convenience wrapper: download → reuse existing local PDF loader.
    Returns the same doc objects as `load_local_pdfs`.
    """
    paths = download_gdrive_pdfs(folder_id=folder_id, file_ids=file_ids, out_dir=out_dir)
    if not paths:
        return []

    # Reuse your existing local PDF loader to produce docs compatible with the rest of the pipeline.
    from .pdf_loader import load_local_pdfs
    return load_local_pdfs(out_dir)
