"""Page Administration : ajouter, suivre, relancer. Streamlit met en file ; le worker GitHub indexe."""
import uuid
import streamlit as st
import ui
from rag import catalogue
from rag.github import trigger_workflow
from rag.worker import MAX_ATTEMPTS, month_usage

settings = ui.load_settings()
db = ui.database(settings)
counts = db.row("""select count(*) filter (where status = 'indexed') as indexed,
                          count(*) filter (where status = 'queued') as queued,
                          count(*) filter (where status = 'processing') as processing,
                          (select count(*) from documents where reserved) as reserved from versions""")
ui.hero("Administration", "Documents, indexation et synchronisation", [ui.ENVIRONMENTS[settings.environment]])
columns = st.columns(4)
columns[0].metric("Indexés", counts["indexed"])
columns[1].metric("En attente", counts["queued"] + counts["processing"])
columns[2].metric("Réservés", counts["reserved"])
columns[3].metric("Tokens ce mois-ci", f"{month_usage(db) / 1e6:.2f} M", help=f"Budget : {settings.token_budget:,} tokens")


def launch(workflow, **inputs):
    try:
        trigger_workflow(settings, workflow, {"environment": settings.environment, **inputs})
        st.success("Workflow lancé. Il démarre dans quelques secondes, indépendamment de cette page.")
    except Exception as error:
        st.error(f"Lancement impossible : {ui.explain(error)} Les documents en file ne sont pas perdus : "
                 "réessayer avec « Lancer le worker ».")


STAGES = {"download": "Fichier", "extraction": "Extraction", "quality": "Qualité", "chunking": "Découpage",
          "saving": "Écriture SQL", "comparison": "Comparaison", "embedding_indexing": "Embedding + index",
          "activation": "Activation", "cleanup": "Ménage"}


def show_measures():
    """Durées (en secondes) des derniers jobs, une ligne par job."""
    jobs = db.rows("""select d.title, v.number, j.status, j.result from jobs j
                      join versions v on v.id = j.version_id join documents d on d.id = v.document_id
                      where j.result ? 'seconds' order by j.finished_at desc limit 20""")
    if not jobs:
        st.caption("Aucune mesure : elles sont enregistrées à partir de la prochaine indexation.")
        return
    table = []
    for job in jobs:
        result, seconds = job["result"], job["result"]["seconds"]
        table.append({"Document": f"{job['title'][:50]} · v{job['number']}", "État": job["status"],
                      "Total (s)": round(sum(seconds.values()), 2), **{label: seconds.get(k) for k, label in STAGES.items()},
                      "Pages": result.get("pages"), "Chunks": result.get("chunks"),
                      "Envoyés": result.get("embedded"), "Tokens": result.get("tokens")})
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("Durées en secondes. Pinecone calcule et range les vecteurs en un seul appel : une seule mesure. "
               "Un job en échec s'arrête à l'étape fautive.")


def show_version(row):
    st.caption(row["history"])
    result = row["result"] or {}
    if "new" in result:
        st.caption(f"Chunks : {result['new']} nouveaux, {result['kept']} conservés, {result['removed']} retirés, "
                   f"{result['embedded']} envoyés à Pinecone")
    if result.get("seconds"):
        st.caption("Durées : " + " · ".join(f"{label} {result['seconds'][k]:.2f} s"
                                               for k, label in STAGES.items() if k in result["seconds"]))
    if row["error"]:
        st.error(f"Essai {row['attempts']}/{MAX_ATTEMPTS} : {row['error']}")
    if row["ocr_pages"]:
        st.warning(f"{len(row['ocr_pages'])} page(s) sans texte exploitable : {row['ocr_pages'][:20]}")
    st.caption(f"SHA-256 {row['sha256'][:12]}… · {row['size_bytes'] / 1e6:.1f} Mo · {row['storage_path']}")
    if row["withdrawn_at"]:
        if st.button("Restaurer et mettre en file", key=f"restore_{row['id']}"):
            catalogue.restore_document(db, row["document_id"])
            st.rerun()
    elif row["reserved"]:
        if st.button("Libérer et mettre en file", key=f"release_{row['id']}"):
            catalogue.release_document(db, row["document_id"])
            st.rerun()
    elif row["status"] in ("failed", "stored"):
        if st.button("Remettre en file", key=f"retry_{row['id']}"):
            catalogue.queue_version(db, row["id"])
            st.rerun()
    elif row["active"]:
        if st.button("Retirer de la recherche", key=f"withdraw_{row['id']}"):
            catalogue.withdraw_document(db, row["document_id"])
            st.rerun()


# st.tabs exécuterait les trois sections à chaque clic. Ici, seule la section affichée s'exécute.
section = st.segmented_control("Section", ["Suivi", "Ajouter un document", "Synchroniser l'AMMC"], default="Suivi",
                               key="section", label_visibility="collapsed") or "Suivi"

if section == "Suivi":
    left, right = st.columns(2)
    if left.button("Lancer le worker", icon=":material/play_arrow:", type="primary", use_container_width=True):
        launch("worker.yml")
    if right.button("Actualiser", icon=":material/refresh:", use_container_width=True):
        st.rerun()
    if counts["queued"]:
        st.caption(f"{counts['queued']} document(s) en file : ils attendent le prochain passage du worker.")
    with st.expander("Mesures des dernières indexations", icon=":material/timer:"):
        show_measures()
    labels = {"active": "À traiter ou à vérifier", "reserved": "Réservés", "withdrawn": "Retirés", "all": "Tous"}
    view = st.radio("Afficher", list(labels), format_func=labels.get, horizontal=True, label_visibility="collapsed")
    search = st.text_input("Rechercher un titre", placeholder="Ex. Managem") if view == "all" else ""
    condition = {"active": "v.status in ('stored', 'queued', 'processing', 'needs_ocr', 'failed') and not d.reserved",
                 "reserved": "d.reserved", "withdrawn": "d.withdrawn_at is not null and v.status <> 'superseded'",
                 "all": "d.title ilike %(search)s"}[view]
    # Une seule requête pour toute la liste : chaque version arrive avec son historique et son dernier job.
    rows = db.rows(f"""select v.*, d.title, d.reserved, d.withdrawn_at, d.current_version_id = v.id as active,
                              job.attempts, job.error, job.result,
                              (select string_agg(new_status || to_char(at, ' (HH24:MI:SS)'), ' → ' order by id)
                               from status_history where version_id = v.id) as history
                       from versions v join documents d on d.id = v.document_id
                       left join lateral (select * from jobs where version_id = v.id
                                          order by id desc limit 1) job on true
                       where {condition}
                       order by v.id desc limit 30""", {"search": f"%{search}%"})
    if not rows:
        st.caption("Aucun document dans cette vue.")
    for row in rows:
        badges = ui.STATUSES[row["status"]] + (" :orange-badge[réservé]" if row["reserved"] else "")
        with st.expander(f"{row['title'][:75]} · v{row['number']} {badges}"):
            show_version(row)

if section == "Ajouter un document":
    kind = st.radio("Type", ["Nouveau document", "Nouvelle version"], horizontal=True, label_visibility="collapsed")
    if kind == "Nouveau document":           # hors du formulaire : les champs « nouveau » s'affichent au choix
        NEW = "new"
        companies = {None: "Aucune", NEW: "➕ Nouvelle société…"} | ui.company_names(db, aliases=True)
        categories = ui.category_names(db) | {NEW: "➕ Nouveau type…"}
        left, right = st.columns(2)
        issuer = left.selectbox("Société", list(companies), format_func=companies.get)
        category = right.selectbox("Type de document", list(categories), format_func=categories.get)
        if issuer == NEW:
            company = left.text_input("Nom de la société", max_chars=100)
            aliases = left.text_input("Autres noms (facultatif)", max_chars=200, placeholder="Séparés par des virgules")
            sector = left.text_input("Secteur (facultatif)", max_chars=100)
        if category == NEW:
            new_category = right.text_input("Nom du type", max_chars=60)
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("Fichier PDF (50 Mo maximum)", type="pdf")
        if kind == "Nouvelle version":
            titles = {r["id"]: r["title"] for r in db.rows(
                "select id, title from documents where not reserved and withdrawn_at is null order by title")}
            target = st.selectbox("Document à remplacer", list(titles), format_func=titles.get)
        else:
            title = st.text_input("Titre")
            published = st.date_input("Date de publication", value=None, format="DD/MM/YYYY")
        start_worker = st.checkbox("Lancer l'indexation tout de suite", value=True,
                                   help="Décocher pour laisser le document en file et observer son état dans Supabase.")
        sent = st.form_submit_button("Enregistrer", type="primary")
    if sent and (not file or (kind != "Nouvelle version" and not title.strip())):
        st.warning("Choisir un fichier et un titre.")
    elif sent and kind == "Nouveau document" and category == NEW and not new_category.strip():
        st.warning("Indiquer le nom du type de document.")
    elif sent:
        try:
            if kind == "Nouvelle version":
                doc = db.row("""select id, title, category, issuer_id, publication_id, source_url, origin
                                from documents where id=%s""", (target,))
                publication = None
            else:
                if issuer == NEW:
                    issuer, created = catalogue.register_company(db, company, aliases.split(","), sector.strip())
                    name = ui.company_names(db)[issuer]
                    st.info(f"Société créée : {name}." if created else f"Société déjà connue : document rattaché à {name}.")
                if category == NEW:
                    category = ui.find_category(db, new_category)
                key = uuid.uuid4().hex[:16]
                publication = {"id": f"pub-{key}", "title": title.strip(), "category": category, "published_at": published,
                               "issuers": [{"id": issuer, "evidence": "upload"}] if issuer else []}
                doc = {"id": f"upload-{key}", "title": title.strip(), "category": category, "issuer_id": issuer,
                       "publication_id": publication["id"], "origin": "upload"}
            saved = catalogue.register_file(db, ui.storage(settings), doc, file.getvalue(), file.name,
                                            publication=publication, queue=True)
            if saved["result"] in ("new", "new_version"):
                st.success("Document enregistré et mis en file.")
                if start_worker:
                    launch("worker.yml")
                else:
                    st.info("Pour l'indexer : « Lancer le worker », onglet Suivi.")
            else:
                twin = db.row("select title, withdrawn_at from documents where id=%s", (saved["document_id"],))
                hint = " Il est retiré : le restaurer depuis Suivi > Retirés." if twin["withdrawn_at"] else ""
                st.info(f"Fichier déjà présent, aucun travail à faire : « {twin['title']} ».{hint}")
        except Exception as error:
            st.error(f"Ajout impossible : {ui.explain(error)}")

if section == "Synchroniser l'AMMC":
    st.markdown("Cherche les nouvelles publications des sociétés suivies sur ammc.ma, puis les indexe. "
                "Cinq nouveaux documents maximum par exécution : les suivants passent la fois d'après. "
                "Sans dates, la recherche reprend où la précédente s'est arrêtée.")
    last = (db.row("select last_run from sync_state") or {}).get("last_run")
    if last:
        st.caption(f"Dernière exécution : {last['at'][:16].replace('T', ' ')} UTC, {last['seconds']:.0f} s, "
                   f"publications du {last['since']} au {last['until']}")
        names = {"discovered": "Trouvés", "downloaded": "Téléchargés", "queued": "Mis en file",
                 "skipped": "Ignorés", "deferred": "Reportés", "failed": "En échec"}
        for column, (key, label) in zip(st.columns(len(names)), names.items()):
            column.metric(label, last[key])
    with st.form("sync"):
        companies = ui.company_names(db, monitored_only=True)
        issuer = st.selectbox("Société", [None, *companies], format_func=lambda i: companies.get(i, "Toutes"))
        since, until = st.columns(2)
        start = since.date_input("Depuis", None, format="DD/MM/YYYY")
        end = until.date_input("Jusqu'au", None, format="DD/MM/YYYY")
        release = st.checkbox("Indexer aussi les documents réservés trouvés")
        if st.form_submit_button("Lancer la synchronisation", type="primary"):
            launch("ammc.yml", since=str(start or ""), until=str(end or ""), issuer=str(issuer or ""),
                   release=str(release).lower())
if settings.github_repo:
    st.caption(f"[Voir les exécutions sur GitHub](https://github.com/{settings.github_repo}/actions)")
