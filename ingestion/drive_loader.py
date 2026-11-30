"""Google Drive folder inspection and PDF download utility.

Supports:
1. Authenticated Google Drive API v3 via service account JSON (path supplied via env var).
2. Public shared folder download via `gdown` if installed.
3. Explicit, reproducible manual download and Google Colab mount instructions when
   authenticated access or internet connectivity is unavailable.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


MANUAL_DOWNLOAD_INSTRUCTIONS = """
Google Drive authenticated API access is not configured in this environment.
To ingest the annual reports locally, choose one of the following options:

Option A — Manual Download (Recommended for Local Development):
1. Open the shared Google Drive folder:
   https://drive.google.com/drive/folders/{folder_id}
2. Download all PDF annual reports into:
   {target_dir}
3. Run:
   python scripts/ingest_documents.py

Option B — Authenticated Google Drive API (Service Account):
1. Create a Google Cloud service account with Drive read-only access and download its JSON key
   to a secure location OUTSIDE this Git repository.
2. Share the Drive folder with the service account email (Viewer role).
3. Set GOOGLE_SERVICE_ACCOUNT_FILE=/absolute/path/to/service_account.json in your .env file.
4. Run:
   python scripts/ingest_documents.py --from-drive

Option C — Google Colab Mount:
   from google.colab import drive
   drive.mount('/content/drive')
   # Copy PDFs from mounted Drive folder into data/reports/
""".strip()


class DriveLoader:
    """Lists and downloads PDF annual reports from a Google Drive folder."""

    def __init__(
        self,
        folder_id: str,
        target_dir: str | Path,
        service_account_file: Optional[str] = None,
    ) -> None:
        self.folder_id = folder_id
        self.target_dir = Path(target_dir)
        self.target_dir.mkdir(parents=True, exist_ok=True)
        self.service_account_file = service_account_file

    def _build_drive_service(self) -> Any:
        if not self.service_account_file:
            raise RuntimeError("GOOGLE_SERVICE_ACCOUNT_FILE is not set.")
        cred_path = Path(self.service_account_file)
        if not cred_path.exists():
            raise FileNotFoundError(f"Service account file not found: {cred_path}")

        from google.oauth2 import service_account  # type: ignore
        from googleapiclient.discovery import build  # type: ignore

        scopes = ["https://www.googleapis.com/auth/drive.readonly"]
        creds = service_account.Credentials.from_service_account_file(
            str(cred_path), scopes=scopes
        )
        return build("drive", "v3", credentials=creds)

    def list_pdf_files(self) -> List[Dict[str, Any]]:
        """List PDF files inside the configured Google Drive folder."""
        service = self._build_drive_service()
        query = (
            f"'{self.folder_id}' in parents and "
            "mimeType = 'application/pdf' and trashed = false"
        )
        results = (
            service.files()
            .list(
                q=query,
                pageSize=50,
                fields="files(id, name, size, mimeType, modifiedTime)",
            )
            .execute()
        )
        return results.get("files", [])

    def download_pdfs(self, overwrite: bool = False) -> Dict[str, Any]:
        """Download all PDFs from the Google Drive folder into target_dir."""
        if self.service_account_file:
            try:
                from googleapiclient.http import MediaIoBaseDownload  # type: ignore

                service = self._build_drive_service()
                files = self.list_pdf_files()
                downloaded: List[str] = []
                skipped: List[str] = []

                for item in files:
                    dest = self.target_dir / item["name"]
                    if dest.exists() and not overwrite:
                        skipped.append(str(dest))
                        continue
                    request = service.files().get_media(fileId=item["id"])
                    with io.FileIO(dest, "wb") as fh:
                        downloader = MediaIoBaseDownload(fh, request)
                        done = False
                        while not done:
                            _, done = downloader.next_chunk()
                    downloaded.append(str(dest))
                    logger.info("Downloaded %s from Google Drive", item["name"])

                return {
                    "status": "OK",
                    "method": "google_drive_api",
                    "downloaded": downloaded,
                    "skipped": skipped,
                }
            except Exception as exc:
                logger.warning("Google Drive API download failed: %s", exc)
                return {
                    "status": "UNAVAILABLE",
                    "error": str(exc),
                    "instructions": self.get_manual_instructions(),
                }

        # Fallback: try gdown for publicly shared folders
        try:
            import gdown  # type: ignore

            url = f"https://drive.google.com/drive/folders/{self.folder_id}"
            paths = gdown.download_folder(
                url=url,
                output=str(self.target_dir),
                quiet=False,
                use_cookies=False,
            )
            return {
                "status": "OK",
                "method": "gdown",
                "downloaded": paths or [],
                "skipped": [],
            }
        except Exception as exc:
            logger.info("Drive download unavailable (%s); returning manual instructions.", exc)
            return {
                "status": "UNAVAILABLE",
                "error": str(exc),
                "instructions": self.get_manual_instructions(),
            }

    def get_manual_instructions(self) -> str:
        return MANUAL_DOWNLOAD_INSTRUCTIONS.format(
            folder_id=self.folder_id,
            target_dir=self.target_dir.resolve(),
        )
