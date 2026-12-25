-- Schéma S5. Exécuté par le bootstrap dans le schéma PostgreSQL « dev » ou « main ».
-- Tout est idempotent : on peut relancer le script sans rien perdre.

create table if not exists issuers (
    id          integer primary key,              -- identifiant AMMC, ou numéro local (société ajoutée à la main)
    name        text not null,
    sector      text,
    profile     jsonb not null default '{}',      -- fiche AMMC complète : dirigeants, actionnaires…
    fetched_at  timestamptz,
    aliases     text[] not null default '{}',     -- autres noms : « AWB » pour Attijariwafa bank
    monitored   boolean not null default true     -- suivie par la synchronisation AMMC ?
);
alter table issuers add column if not exists aliases text[] not null default '{}';     -- bases créées avant cet ajout
alter table issuers add column if not exists monitored boolean not null default true;
create sequence if not exists local_issuer_ids start 1000000;                          -- loin des identifiants AMMC

-- Une PUBLICATION est une annonce sur le site de l'AMMC. Un DOCUMENT est un fichier.
-- Un même document peut être lié à plusieurs publications.
create table if not exists publications (
    id             text primary key,
    title          text not null,
    category       text,
    url            text,
    published_at   date,          -- date de publication (absente pour les états financiers)
    published_raw  text,          -- valeur exacte lue sur le site
    reporting_year integer,       -- exercice concerné, à ne pas confondre avec la publication
    reporting_type text,          -- « Rapports annuels », « Rapports 1er semestre »…
    event_date     date,          -- date de l'événement (franchissement de seuil)
    is_digest      boolean not null default false,
    first_seen_at  timestamptz not null default now()
);

create table if not exists publication_issuers (
    publication_id text references publications(id) on delete cascade,
    issuer_id      integer references issuers(id),
    evidence       text,          -- comment le lien a été établi
    primary key (publication_id, issuer_id)
);

create table if not exists documents (
    id                  text primary key,
    title               text not null,
    category            text,
    issuer_id           integer references issuers(id),
    publication_id      text references publications(id),
    source_url          text,
    origin              text not null check (origin in ('dataset', 'upload', 'ammc')),
    event_stage         text check (event_stage in ('announced', 'completed')),  -- déduit du titre
    reserved            boolean not null default false,
    current_version_id  bigint,   -- LA version visible par la recherche (null = aucune)
    withdrawn_at        timestamptz                  -- retrait volontaire : seul « Restaurer » l'annule
);
alter table documents add column if not exists withdrawn_at timestamptz;   -- bases créées avant cet ajout

create table if not exists publication_documents (
    publication_id text references publications(id) on delete cascade,
    document_id    text references documents(id) on delete cascade,
    source_url     text not null,
    role           text,
    primary key (publication_id, source_url)
);

create table if not exists versions (
    id            bigint generated always as identity primary key,
    document_id   text not null references documents(id) on delete cascade,
    number        integer not null,
    sha256        text not null,
    storage_path  text not null,
    size_bytes    bigint not null,
    acquired_at   timestamptz not null default now(),   -- quand NOUS avons récupéré le fichier
    last_modified text,                                 -- en-tête HTTP du site source
    status        text not null default 'stored' check (status in
        ('stored', 'queued', 'processing', 'indexed', 'needs_ocr', 'failed', 'superseded', 'withdrawn')),
    page_count    integer,
    ocr_pages     integer[] not null default '{}',      -- pages sans texte exploitable
    unique (document_id, number)
);
create index if not exists versions_sha on versions(sha256);

-- Un chunk = un texte unique dans un document. Un chunk = un vecteur.
create table if not exists chunks (
    id          text primary key,                       -- document_id:hash du texte
    document_id text not null references documents(id) on delete cascade,
    text        text not null,
    tokens      integer not null,
    indexed_at  timestamptz                             -- null = pas (ou plus) dans Pinecone
);
create index if not exists chunks_document on chunks(document_id);

-- Où ce texte apparaît-il, dans quelle version ? La provenance ne dépend pas du vecteur.
create table if not exists chunk_locations (
    version_id bigint references versions(id) on delete cascade,
    page       integer,
    part       integer,
    chunk_id   text not null references chunks(id) on delete cascade,
    primary key (version_id, page, part)
);
create index if not exists locations_chunk on chunk_locations(chunk_id);

create table if not exists jobs (
    id           bigint generated always as identity primary key,
    version_id   bigint not null references versions(id) on delete cascade,
    status       text not null default 'queued' check (status in ('queued', 'running', 'done', 'failed')),
    attempts     integer not null default 0,
    error        text,
    result       jsonb,                                 -- compteurs et durée de chaque étape
    created_at   timestamptz not null default now(),
    heartbeat_at timestamptz,                           -- dernier signe de vie du worker
    finished_at  timestamptz
);
create unique index if not exists one_active_job on jobs(version_id) where status in ('queued', 'running');

-- Historique des états, rempli automatiquement : c'est ce qu'on observe pendant le TP.
create table if not exists status_history (
    id         bigint generated always as identity primary key,
    version_id bigint not null,
    old_status text,
    new_status text not null,
    at         timestamptz not null default clock_timestamp()
);

create or replace function log_status() returns trigger language plpgsql as $$
begin
    if tg_op = 'INSERT' then
        insert into status_history(version_id, new_status) values (new.id, new.status);
    elsif old.status <> new.status then
        insert into status_history(version_id, old_status, new_status) values (new.id, old.status, new.status);
    end if;
    return new;
end $$;
create or replace trigger versions_history after insert or update on versions
    for each row execute function log_status();

-- Dernière barrière : la base refuse tout job sur un document réservé ou retiré, d'où qu'il vienne.
create or replace function refuse_reserved() returns trigger language plpgsql as $$
begin
    if exists (select 1 from versions v join documents d on d.id = v.document_id
               where v.id = new.version_id and d.reserved) then
        raise exception 'Document réservé : le libérer avant de créer un job';
    end if;
    if exists (select 1 from versions v join documents d on d.id = v.document_id
               where v.id = new.version_id and d.withdrawn_at is not null) then
        raise exception 'Document retiré : le restaurer avant de créer un job';
    end if;
    return new;
end $$;
create or replace trigger jobs_not_reserved before insert on jobs
    for each row execute function refuse_reserved();

-- Synchronisation AMMC : tout ce qui est publié jusqu'à cette date a été traité. Une seule ligne.
create table if not exists sync_state (
    id             integer primary key default 1 check (id = 1),
    complete_until date,                                -- null : aucune synchronisation automatique encore
    last_run       jsonb                                -- durée et compteurs de la dernière exécution
);
alter table sync_state alter column complete_until drop not null;           -- bases créées avant cet ajout
alter table sync_state add column if not exists last_run jsonb;

-- La recherche ne lit QUE cette vue : version courante, rien d'autre.
create or replace view active_passages as
select c.id as chunk_id, c.text, d.id as doc_id, d.title, d.category, d.event_stage, d.source_url,
       d.issuer_id, i.name as issuer, p.published_at, p.reporting_year, p.reporting_type, p.event_date,
       v.number as version, array_agg(distinct l.page order by l.page) as pages
from documents d
join versions v on v.id = d.current_version_id
join chunk_locations l on l.version_id = v.id
join chunks c on c.id = l.chunk_id
left join issuers i on i.id = d.issuer_id
left join publications p on p.id = d.publication_id
group by c.id, d.id, i.name, p.id, v.id;

-- Consommation d'embeddings, commune aux deux environnements : le quota Pinecone l'est aussi.
create table if not exists public.embedding_usage (
    id          bigint generated always as identity primary key,
    environment text not null,
    job_id      bigint,
    tokens      integer not null,
    at          timestamptz not null default now()
);
alter table public.embedding_usage enable row level security;
