"""Stockage vectoriel. Deux classes avec les mêmes méthodes : create, count, add, delete, search.

- QdrantStore   : mode local, vecteurs E5-small calculés sur le PC (développement et tests).
- PineconeStore : mode cloud, vecteurs E5-large calculés par Pinecone.

Ajouter deux fois le même identifiant remplace le vecteur : pas de doublon.
Mais Pinecone recalcule l'embedding : les tokens, eux, sont consommés deux fois."""
import uuid
from config import DIM

PINECONE_MODEL = "multilingual-e5-large"


class QdrantStore:
    OPERATORS = {"$gte": "gte", "$lte": "lte"}

    def __init__(self, client, name, encoder):
        self.client, self.name, self.encoder = client, name, encoder

    @staticmethod
    def _point(chunk_id):
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))   # Qdrant exige un UUID

    def create(self):
        from qdrant_client import models
        if not self.client.collection_exists(self.name):
            self.client.create_collection(self.name, vectors_config=models.VectorParams(
                size=DIM, distance=models.Distance.COSINE))

    def count(self):
        return self.client.count(self.name, exact=True).count

    def add(self, records):
        from qdrant_client import models
        vectors = self.encoder.passages([r["text"] for r in records])
        self.client.upsert(self.name, wait=True, points=[
            models.PointStruct(id=self._point(r["chunk_id"]), vector=v, payload=r)
            for r, v in zip(records, vectors)])

    def delete(self, chunk_ids):
        from qdrant_client import models
        self.client.delete(self.name, models.PointIdsList(points=[self._point(i) for i in chunk_ids]), wait=True)

    def search(self, question, top_k, filters=None):
        from qdrant_client import models
        conditions = []
        for field, rule in (filters or {}).items():
            if "$in" in rule:
                conditions.append(models.FieldCondition(key=field, match=models.MatchAny(any=rule["$in"])))
            else:
                conditions.append(models.FieldCondition(key=field, range=models.Range(
                    **{self.OPERATORS[op]: value for op, value in rule.items()})))
        found = self.client.query_points(self.name, query=self.encoder.query(question), limit=top_k,
                                         query_filter=models.Filter(must=conditions) if conditions else None)
        return [{"chunk_id": p.payload["chunk_id"], "score": float(p.score)} for p in found.points]


class PineconeStore:
    def __init__(self, pc, name, namespace):
        self.pc, self.name, self.namespace = pc, name, namespace
        self.index = pc.Index(name) if pc.has_index(name) else None

    def create(self):
        # Index « intégré » : on envoie du texte, Pinecone calcule les vecteurs E5.
        # Offre gratuite (Starter) : AWS us-east-1 uniquement.
        if self.index is None:
            self.pc.create_index_for_model(name=self.name, cloud="aws", region="us-east-1",
                embed={"model": PINECONE_MODEL, "field_map": {"text": "text"}})
            self.index = self.pc.Index(self.name)

    def count(self):
        namespaces = self.index.describe_index_stats().namespaces
        return namespaces[self.namespace].vector_count if self.namespace in namespaces else 0

    def add(self, records):
        self.index.upsert_records(namespace=self.namespace,
                                  records=[{"_id": r["chunk_id"], **r} for r in records])

    def delete(self, chunk_ids):
        for start in range(0, len(chunk_ids), 1000):
            self.index.delete(ids=chunk_ids[start:start + 1000], namespace=self.namespace)

    def search(self, question, top_k, filters=None):
        response = self.index.search(namespace=self.namespace, top_k=top_k, inputs={"text": question},
                                     filter=filters or None, fields=["chunk_id"])
        return [{"chunk_id": h.fields["chunk_id"], "score": float(h.score)} for h in response.result.hits]
