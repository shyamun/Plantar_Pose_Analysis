# v38.18 — Google Drive Cloud Storage

- Added Settings → Cloud Storage.
- Drive folder link is configured first, followed by Google account email and Google OAuth client JSON.
- OAuth connection verifies the signed-in Google account and lists the linked folder plus its immediate subfolders.
- The selected folder becomes the cloud backup root.
- Every completed Static, Postural, Spot Marching and Dynamic session is uploaded in the background.
- The local session structure is mirrored as Patient → test type → timestamp.
- Processing completion triggers a second sync so derived processed files are included.
- Cloud failures never invalidate or delete local test data.
- Added Google Drive API/OAuth dependencies and PyInstaller hidden imports.
- The supplied Drive folder link is the default link; cloud backup remains disabled until enabled in Settings.
