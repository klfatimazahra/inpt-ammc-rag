# Assistant sociétés cotées (S5)

RAG sur les publications AMMC de sept sociétés cotées. Nouveauté S5 : l'indexation est un vrai pipeline,
indépendant de l'application et de votre ordinateur.

```
Streamlit ── upload ──► Supabase Storage (PDF)
    │                   Supabase PostgreSQL (documents, versions, chunks, jobs)
    │                          ▲
    └─ déclenche ─► GitHub Actions : worker ──► Pinecone (vecteurs)
                         ▲
                     ammc.ma (synchronisation)
```

## Mise en route

1. Créer un projet Supabase (Free) et récupérer l'URL PostgreSQL « Session pooler », l'URL du projet et la clé secrète.
2. Dans GitHub : **Settings > Secrets and variables > Actions**, ajouter les secrets
   `DATABASE_URL`, `SUPABASE_URL`, `SUPABASE_SECRET_KEY`, `PINECONE_API_KEY`, `DATASET_URL`
   et la variable `DATASET_SHA256`.
3. **Actions > 1. Initialiser le corpus > Run workflow**, environnement `dev`, puis `main`.
4. Sur Streamlit Cloud, déployer `app.py` avec les variables de `.env.example` dans les Secrets.

Le corpus `main` consomme environ 2,8 M de tokens d'embeddings sur les 5 M mensuels de Pinecone : l'indexer une seule fois.

## Le cycle de vie

`stored → queued → processing → indexed`, ou `needs_ocr` / `failed`. Une nouvelle version remplace l'ancienne
(`superseded`) en une transaction, quand tous ses vecteurs sont prêts.

```sql
set search_path to dev;
select status, count(*) from versions group by status;
select * from status_history order by id desc limit 10;
select title from documents where reserved;
```

## Règles de fonctionnement

- **Ajout** : l'indexation démarre seule. Décocher « Lancer l'indexation tout de suite » laisse le document `queued`.
  Si GitHub ne répond pas, il reste en file : « Lancer le worker » suffit.
- **Société** : à l'ajout d'un document, en choisir une ou la créer (nom, autres noms, secteur). « LABEL VIE S.A. » et
  « Label'Vie » sont reconnus comme la même. La nouvelle société apparaît dans la page Entreprises et les filtres, mais
  `issuers.monitored = false` : la synchronisation AMMC ne la suit pas.
- **Type de document** : liste standard, « Autre », ou un nouveau type, enregistré dans `documents.category`.
- **Retrait** : durable (`documents.withdrawn_at`). La synchronisation ignore le document jusqu'à « Restaurer » (Suivi > Retirés).
- **Synchronisation** : 5 nouveaux documents par exécution, les plus anciens d'abord. `sync_state.complete_until` n'avance
  que si tout a été traité ; sinon l'exécution suivante repart du même point, même après 7 jours.
- **Échec** : le worker est rouge tant qu'un document reste en échec, puis redevient vert une fois l'échec résolu.

## Mesures

- **Question** : trace Langfuse. Sous `retrieve` : `dense_search` (contient `active_passages`, la lecture PostgreSQL),
  puis en BM25 `bm25_load`, `bm25_build`, `bm25_score`.
- **Indexation** : durée de chaque étape et compteurs dans `jobs.result`, affichés dans Administration > Suivi.
- **Synchronisation** : dernière exécution dans `sync_state.last_run`, affichée dans son onglet.

```sql
select version_id, result->'seconds' as durees from jobs order by id desc limit 5;
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `rag/schema.sql` | tables, historique automatique, protection des documents réservés |
| `rag/identity.py` | empreintes, identifiants de chunks, différences entre versions |
| `rag/catalogue.py` | enregistrer une société ou un fichier, créer un job, retirer, restaurer |
| `rag/worker.py` | traiter la file, reprendre après une panne, activer une version |
| `rag/retrieval.py` | chercher, en ne gardant que les versions actives |
| `rag/ammc.py`, `rag/bootstrap.py` | synchronisation AMMC, import initial |

## Tests

```bash
docker run -d -e POSTGRES_PASSWORD=test -p 127.0.0.1:55432:5432 postgres:17
pip install -r requirements-local.txt && python -m pytest -q
```
