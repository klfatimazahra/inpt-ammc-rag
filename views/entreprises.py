"""Page Entreprises : la fiche structurée de l'AMMC et les documents de la société."""
import streamlit as st
import ui

settings = ui.load_settings()
db = ui.database(settings)
companies = ui.company_names(db, aliases=True)
if not companies:
    st.info("Aucune société : lancer le workflow « Initialiser le corpus ».")
    st.stop()

chosen = st.selectbox("Société", list(companies), format_func=companies.get)
issuer = db.row("select * from issuers where id=%s", (chosen,))
profile = issuer["profile"]
ui.hero(issuer["name"], issuer["sector"] or "Secteur non renseigné",
        [f"{label} : {profile[key]}" for key, label in (("Date d'introduction en bourse", "Cotée depuis"),
                                                       ("Compartiment", "Compartiment")) if profile.get(key)])
if issuer["aliases"]:
    st.caption("Autres noms : " + ", ".join(issuer["aliases"]))
if not issuer["monitored"]:
    st.caption("Société ajoutée à la main : pas de fiche AMMC ni de synchronisation automatique.")


def table(key):
    rows = profile.get(key)
    if isinstance(rows, list) and rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.caption("Non renseigné")


people, owners, documents = st.tabs(["Gouvernance", "Actionnaires", "Documents"])
with people:
    st.markdown("##### Dirigeants")
    table("Dirigeants")
    st.markdown("##### Organe de gouvernance")
    table("Membres de l'organe de gouvernance")
    if profile.get("Commissaires aux comptes"):
        st.markdown(f"**Commissaires aux comptes :** {profile['Commissaires aux comptes']}")
with owners:
    table("Principaux actionnaires")
with documents:
    rows = db.rows("""select d.title as "Titre", d.category as "Type", p.published_at as "Publié le",
                             p.reporting_year as "Exercice", d.source_url as "Source"
                      from documents d left join publications p on p.id = d.publication_id
                      where d.issuer_id=%s and d.current_version_id is not null
                      order by coalesce(p.published_at, make_date(p.reporting_year, 12, 31)) desc nulls last""", (chosen,))
    for row in rows:
        row["Type"] = ui.CATEGORIES.get(row["Type"], row["Type"])
    st.caption(f"{len(rows)} documents consultables par l'assistant")
    st.dataframe(rows, hide_index=True, use_container_width=True, column_config={
        "Source": st.column_config.LinkColumn(display_text="ouvrir"),
        "Publié le": st.column_config.DateColumn(format="DD/MM/YYYY"),
        "Exercice": st.column_config.NumberColumn(format="%d")})
if issuer["fetched_at"]:
    st.caption(f"Fiche publiée par l'AMMC, relevée le {issuer['fetched_at']:%d/%m/%Y}.")
