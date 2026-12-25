"""Déclencher un workflow GitHub depuis Streamlit. Le jeton reste côté serveur et n'a qu'un droit :
« Actions : lecture et écriture » sur ce seul dépôt."""


def trigger_workflow(settings, workflow, inputs):
    import httpx
    if not settings.github_token or not settings.github_repo:
        raise ValueError("Configurer GH_WORKFLOW_TOKEN et GH_REPO")
    response = httpx.post(
        f"https://api.github.com/repos/{settings.github_repo}/actions/workflows/{workflow}/dispatches",
        headers={"Authorization": f"Bearer {settings.github_token}", "Accept": "application/vnd.github+json"},
        json={"ref": "main", "inputs": inputs}, timeout=20)
    if response.status_code not in (200, 204):
        raise ValueError(f"GitHub refuse le déclenchement (HTTP {response.status_code})")
