import json
from io import BytesIO

import numpy as np


class WorkspaceStorageError(RuntimeError):
    pass


class WorkspaceStore:
    def __init__(self, client, owner):
        self.client = client
        self.prefix = f"workspaces/{owner}/"

    async def read(self, path):
        from vercel.blob.errors import BlobError

        try:
            result = await self.client.get(self.prefix + path, access="private")
            if result is None or result.status_code != 200 or result.stream is None:
                return None
            return b"".join([item async for item in result.stream])
        except BlobError as exc:
            raise WorkspaceStorageError(type(exc).__name__) from None

    async def write(self, path, data, content_type):
        from vercel.blob.errors import BlobError

        try:
            await self.client.put(
                self.prefix + path, data, access="private", overwrite=True, content_type=content_type,
            )
        except BlobError as exc:
            raise WorkspaceStorageError(type(exc).__name__) from None

    async def catalog(self):
        from vercel.blob.errors import BlobError

        try:
            page = await self.client.list_objects(prefix=self.prefix + "catalog/", limit=100)
        except BlobError as exc:
            raise WorkspaceStorageError(type(exc).__name__) from None
        paths = [blob.pathname.removeprefix(self.prefix) for blob in page.blobs]
        return [json.loads(data) for path in paths if (data := await self.read(path))]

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
