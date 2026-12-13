import os
import zipfile
from datetime import datetime
from pathlib import Path

import py7zr
import pytest

from portrait_search.catalog.entities import Setting, load_sources
from portrait_search.import_packs import get_source, import_packs

NAME = "Sword and Sorcery - A Pack-1037-1-2-1700000000"


@pytest.fixture
def sources_path(tmp_path: Path) -> Path:
    path = tmp_path / "sources.yaml"
    path.write_text(
        "---\nsources:\n  - id: old  # a comment\n    title: Old\n    game: A\n    setting: scifi\n    path: /old\n"
    )
    return path


@pytest.fixture
def packs(tmp_path: Path) -> Path:
    folder = tmp_path / "packs/pathfinderwrathoftherighteous"
    folder.mkdir(parents=True)
    return folder


def test_import_zip(tmp_path: Path, packs: Path, sources_path: Path) -> None:
    with zipfile.ZipFile(packs / f"{NAME}.zip", "w") as archive:
        for name in ("Elf/FullLength.png", "Elf/Medium.png", "Elf/run.exe", "../../evil/Fulllength.png"):
            archive.writestr(zipfile.ZipInfo(name, (2019, 5, 5, 12, 0, 0)), b"data")

    import_packs(tmp_path / "packs", sources_path)
    import_packs(tmp_path / "packs", sources_path)

    old, new = load_sources(sources_path)
    assert "# a comment" in sources_path.read_text()
    assert new.title == "Sword and Sorcery - A Pack"
    assert new.url == "https://www.nexusmods.com/pathfinderwrathoftherighteous/mods/1037"
    assert new.setting == Setting.FANTASY
    # THEN only portraits are unpacked, only inside the folder, and their dates stay
    files = [path.relative_to(tmp_path / "packs") for path in (tmp_path / "packs").rglob("*.*") if path.is_file()]
    unpacked = {
        str(file.relative_to(packs.relative_to(tmp_path / "packs") / NAME)) for file in files if NAME in file.parts
    }
    assert unpacked == {"Elf/Fulllength.png", "Elf/Medium.png"}
    assert not (tmp_path / "evil").exists() and not (packs.parent / "evil").exists()
    assert datetime.fromtimestamp((new.path / "Elf/Fulllength.png").stat().st_mtime).year == 2019


def test_import_7z(tmp_path: Path, packs: Path, sources_path: Path) -> None:
    portrait = tmp_path / "Fulllength.png"
    portrait.write_bytes(b"data")
    old = datetime(2020, 1, 1).timestamp()
    os.utime(portrait, (old, old))
    with py7zr.SevenZipFile(packs / "My pack.7z", "w") as archive:
        archive.write(portrait, "Portraits/Dwarf/Fulllength.png")

    import_packs(tmp_path / "packs", sources_path)
    source = load_sources(sources_path)[1]
    assert (source.id, source.url) == ("pathfinderwrathoftherighteous-my-pack", None)
    assert datetime.fromtimestamp((source.path / "Portraits/Dwarf/Fulllength.png").stat().st_mtime).year == 2020


def test_archive_without_portraits(tmp_path: Path, packs: Path, sources_path: Path) -> None:
    with zipfile.ZipFile(packs / "Other mod.zip", "w") as archive:
        archive.writestr("readme.txt", "hello")
    import_packs(tmp_path / "packs", sources_path)
    assert len(load_sources(sources_path)) == 1


@pytest.mark.parametrize(
    "name, title, mod",
    [
        ("Garion's Portrait Pack - Final Version-92-1-1-1631727502", "Garion's Portrait Pack - Final Version", "92"),
        ("72 Male Teifling Portraits-118-2-1632150961", "72 Male Teifling Portraits", "118"),
        ("NPC Portrayed - Complete 415 5.0 2026-08-23T20-35Z 6MHJqZv8f", "NPC Portrayed - Complete", "415"),
    ],
)
def test_names_of_nexus_archives(name: str, title: str, mod: str) -> None:
    source = get_source(Path(f"/packs/pathfinderwrathoftherighteous/{name}.zip"))
    assert source["title"] == title
    assert source["url"] == f"https://www.nexusmods.com/pathfinderwrathoftherighteous/mods/{mod}"
