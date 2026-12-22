import json
from io import BytesIO

import numpy as np


class WorkspaceStorageError(RuntimeError):
    pass


class WorkspaceStore:
    def __init__(self, owner):
        self.prefix = f"workspaces/{owner}/"

    async def read(self, path):
        from vercel import blob

        try:
            result = await blob.get_blob(self.prefix + path, access="private")
            return result.body
        except blob.BlobNotFoundError:
            return None
        except blob.BlobError as exc:
            raise WorkspaceStorageError(type(exc).__name__) from None

    async def write(self, path, data, content_type):
        from vercel import blob

        try:
            await blob.put_blob(
                self.prefix + path, data, access="private", allow_overwrite=True, content_type=content_type,
            )
        except blob.BlobError as exc:
            raise WorkspaceStorageError(type(exc).__name__) from None

    async def catalog(self):
        from vercel import blob

        documents = []
        try:
            async for entry in blob.query_blobs(prefix=self.prefix + "catalog/", page_size=100):
                data = await self.read(entry.pathname.removeprefix(self.prefix))
                if data:
                    documents.append(json.loads(data))
        except blob.BlobError as exc:
            raise WorkspaceStorageError(type(exc).__name__) from None
        return documents

    async def metadata(self, identifier):
        data = await self.read(f"catalog/{identifier}.json")
        return json.loads(data) if data else None

    async def save(self, metadata, pdf, chunks, vectors):
        identifier = metadata["id"]
        packed = BytesIO()
        np.savez_compressed(packed, vectors=vectors, chunks=json.dumps(chunks, ensure_ascii=False).encode())
        # Publish the catalog entry only after both private objects are durable.
        await self.write(f"files/{identifier}.pdf", pdf, "application/pdf")
        await self.write(f"vectors/{identifier}.npz", packed.getvalue(), "application/octet-stream")
        await self.write(f"catalog/{identifier}.json", json.dumps(metadata).encode(), "application/json")

    async def index(self, identifier):
        content = await self.read(f"vectors/{identifier}.npz")
        if not content:
            raise WorkspaceStorageError("Document index missing")
        with np.load(BytesIO(content), allow_pickle=False) as packed:
            return json.loads(packed["chunks"].tobytes()), packed["vectors"]

    async def file(self, identifier):
        return await self.read(f"files/{identifier}.pdf")
