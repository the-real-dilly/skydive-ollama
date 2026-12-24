"""Custom Playbook Skills loaded from ~/.dilly-ai/stratos/skills/*.md."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


def default_skills_dir() -> Path:
    path = Path.home() / ".dilly-ai" / "stratos" / "skills"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class SkillPlaybook:
    name: str
    triggers: list[str]
    body: str
    path: Path


def _parse_playbook(path: Path) -> SkillPlaybook | None:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return None
    if not raw:
        return None

    stem_words = [w for w in re.split(r"[^a-zA-Z0-9]+", path.stem.lower()) if len(w) >= 3]
    triggers = list(stem_words)
    for line in raw.splitlines()[:6]:
        m = re.match(r"^(?:triggers|keywords)\s*:\s*(.+)$", line.strip(), re.IGNORECASE)
        if m:
            for item in m.group(1).split(","):
                tok = item.strip().lower()
                if tok:
                    triggers.append(tok)

    return SkillPlaybook(
        name=path.stem.replace("_", " ").replace("-", " ").title(),
        triggers=list(dict.fromkeys(triggers)),
        body=raw[:2000],
        path=path,
    )


def load_skills(skills_dir: Path | None = None) -> list[SkillPlaybook]:
    root = skills_dir or default_skills_dir()
    if not root.exists():
        return []
    out: list[SkillPlaybook] = []
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() in (".md", ".txt") and p.name.lower() != "readme.md":
            pb = _parse_playbook(p)
            if pb is not None:
                out.append(pb)
    return out


def match_skills(goal: str, skills_dir: Path | None = None, max_matches: int = 2) -> list[SkillPlaybook]:
    """Return playbooks whose name or triggers match `goal`."""
    low = goal.lower()
    if not low.strip():
        return []
    scored: list[tuple[int, SkillPlaybook]] = []
    for pb in load_skills(skills_dir):
        hits = sum(1 for t in pb.triggers if t and t in low)
        if hits > 0:
            scored.append((hits, pb))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [pb for _hits, pb in scored[:max_matches]]


def format_matched_skills(goal: str, skills_dir: Path | None = None) -> str:
    matched = match_skills(goal, skills_dir=skills_dir)
    if not matched:
        return ""
    blocks = [f"### Skill: {pb.name}\n{pb.body}" for pb in matched]
    return "\n\nACTIVE PLAYBOOK SKILLS (follow these user-defined playbooks):\n" + "\n\n".join(blocks)


def save_skill_playbook(name: str, content: str, skills_dir: Path | None = None) -> Path:
    """Save a custom playbook markdown file into the skills directory."""
    root = skills_dir or default_skills_dir()
    root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_") or "custom_skill"
    target = root / f"{slug[:48]}.md"
    target.write_text(content.strip() + "\n", encoding="utf-8")
    return target
