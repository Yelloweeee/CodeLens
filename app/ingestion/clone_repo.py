from pathlib import Path
from git import Repo

from app.analysis.repository_index import canonical_repository_id, repository_name_from_url


DATA_DIR = Path("data")


def clone_repository(repo_url: str) -> Path:
    """
    Clone a public GitHub repository into the data directory.

    Returns the local path of the cloned repository.
    """

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    repository_id = canonical_repository_id(repo_url)
    repo_name = repository_name_from_url(repo_url)
    repo_path = DATA_DIR / repository_id
    legacy_path = DATA_DIR / repo_name

    if not repo_path.exists() and legacy_path.exists():
        legacy_path.rename(repo_path)

    if repo_path.exists():
        raise FileExistsError(
            f"Repository already exists at {repo_path}"
        )

    Repo.clone_from(
        repo_url,
        repo_path,
        depth=1,
    )

    return repo_path