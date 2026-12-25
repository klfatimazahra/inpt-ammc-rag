"""Fichiers originaux : dossier local pour développer, Supabase Storage en ligne."""
from pathlib import Path


class LocalStorage:
    def __init__(self, folder):
        self.folder = Path(folder)

    def save(self, path, data):
        target = self.folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def read(self, path):
        return (self.folder / path).read_bytes()


class SupabaseStorage:
    def __init__(self, url, secret_key, bucket="documents"):
        from supabase import create_client
        if not url or not secret_key:
            raise ValueError("Configurer SUPABASE_URL et SUPABASE_SECRET_KEY")
        self.storage = create_client(url, secret_key).storage
        self.name = bucket

    def create_bucket(self):
        """Bucket privé : aucun document n'est accessible par une URL publique."""
        if self.name not in [b.id for b in self.storage.list_buckets()]:
            self.storage.create_bucket(self.name, options={"public": False})

    def save(self, path, data):
        # upsert : relancer un import interrompu écrase le fichier au lieu d'échouer.
        self.storage.from_(self.name).upload(
            path, data, {"content-type": "application/pdf", "upsert": "true"})

    def read(self, path):
        return self.storage.from_(self.name).download(path)
