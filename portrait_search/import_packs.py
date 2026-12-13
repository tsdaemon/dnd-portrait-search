import os
import re
import shutil
import tempfile
import textwrap
import time
import zipfile
from pathlib import Path, PurePosixPath

import py7zr
import rarfile
import yaml

from portrait_search.catalog.entities import Setting, load_sources
from portrait_search.core.config import Config

# Folders of games are named like in links of Nexus Mods. Portraits fit both Pathfinder games, so it is one game here
GAMES = {
    "pathfinderkingmaker": ("Pathfinder", Setting.FANTASY),
    "pathfinderwrathoftherighteous": ("Pathfinder", Setting.FANTASY),
    "warhammer40kroguetrader": ("Warhammer 40,000: Rogue Trader", Setting.SCIFI),
}
ZIP_UTF8_FLAG = 0x800
PORTRAIT_FILES = {"fulllength.png": "Fulllength.png", "medium.png": "Medium.png", "small.png": "Small.png"}
# Title, id of the mod, version, and the time of the upload
NEXUS_NAMES = [
    re.compile(r"^(?P<title>.+?)-(?P<mod>\d+)-(?P<version>.+)-(?P<uploaded>\d{9,})(?: ?\(\d+\))?$"),
    re.compile(r"^(?P<title>.+?) (?P<mod>\d+) (?P<version>\S+) (?P<uploaded>\d{4}-\d\d-\d\dT\d\d-\d\dZ) \w+$"),
]


def import_packs(folder: Path, sources_path: Path) -> None:
    """Unpacks archives from folders of games, and adds them to the list of sources."""
    known = {source.id for source in load_sources(sources_path)}
    for game_folder in GAMES:
        (folder / game_folder).mkdir(parents=True, exist_ok=True)
    for archive in sorted(folder.glob("*/*")):
        if archive.suffix.lower() not in UNPACK or archive.parent.name not in GAMES:
            continue
        source = get_source(archive)
        if source["id"] in known:
            continue
        count = unpack(archive, Path(source["path"]))
        if not count:
            print(f"{archive.name}: no portraits inside, skipped")
            continue
        # Append to the file instead of writing it again, to keep comments
        with open(sources_path, "a") as file:
            entry = yaml.safe_dump([source], sort_keys=False, allow_unicode=True, width=1000)
            file.write(textwrap.indent(entry, "  "))
        known.add(source["id"])
        print(f"{archive.name}: {count} portraits")


def get_source(archive: Path) -> dict[str, str]:
    domain = archive.parent.name
    game, setting = GAMES[domain]
    match = next((match for name in NEXUS_NAMES if (match := name.match(archive.stem))), None)
    title = match["title"] if match else archive.stem
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    source = {"id": f"{domain}-{match['mod']}-{slug}" if match else f"{domain}-{slug}", "title": title}
    if match:
        source["url"] = f"https://www.nexusmods.com/{domain}/mods/{match['mod']}"
    return source | {"game": game, "setting": setting.value, "path": str(archive.with_suffix(""))}


def unpack(archive: Path, target: Path) -> int:
    """
    Returns the number of portraits. Only takes portrait files, with their dates: they tell if a portrait is older
    than image generators.
    """
    count = 0
    with tempfile.TemporaryDirectory(dir=archive.parent) as temp_folder:
        for path, name in UNPACK[archive.suffix.lower()](archive, Path(temp_folder)):
            parts = [part.rstrip(". ") for part in PurePosixPath(name.replace("\\", "/")).parts[:-1]]
            if any(part in ("", "/") or ":" in part for part in parts):
                continue
            file_name = PORTRAIT_FILES[PurePosixPath(name.replace("\\", "/")).name.lower()]
            destination = target.joinpath(*parts, file_name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            modified = path.stat().st_mtime
            shutil.move(path, destination)
            os.utime(destination, (modified, modified))
            count += file_name == "Fulllength.png"
    return count


def is_portrait(name: str) -> bool:
    return PurePosixPath(name.replace("\\", "/")).name.lower() in PORTRAIT_FILES


def unpack_zip(archive: Path, folder: Path) -> list[tuple[Path, str]]:
    return _unpack_members(zipfile.ZipFile(archive), folder)


def unpack_rar(archive: Path, folder: Path) -> list[tuple[Path, str]]:
    return _unpack_members(rarfile.RarFile(archive), folder)


def _unpack_members(archive: zipfile.ZipFile | rarfile.RarFile, folder: Path) -> list[tuple[Path, str]]:
    result = []
    with archive:
        for i, member in enumerate(archive.infolist()):
            if member.is_dir() or not is_portrait(member.filename):
                continue
            path = folder / str(i)
            with archive.open(member) as source, open(path, "wb") as file:
                shutil.copyfileobj(source, file)
            modified = time.mktime((*member.date_time, 0, 0, -1))
            os.utime(path, (modified, modified))
            result.append((path, get_member_name(member)))
    return result


def get_member_name(member: zipfile.ZipInfo | rarfile.RarInfo) -> str:
    name = str(member.filename)
    # Old archives do not tell the encoding of names, Python reads them as CP437. Chinese Windows uses GBK
    if isinstance(member, zipfile.ZipInfo) and not member.flag_bits & ZIP_UTF8_FLAG and not name.isascii():
        for encoding in ("utf-8", "gbk"):
            try:
                return name.encode("cp437").decode(encoding)
            except UnicodeError:
                continue
    return name


def unpack_7z(archive: Path, folder: Path) -> list[tuple[Path, str]]:
    with py7zr.SevenZipFile(archive) as file:
        names = [name for name in file.getnames() if is_portrait(name)]
        file.extract(path=folder, targets=names)
    return [(folder / name, name) for name in names if (folder / name).is_file()]


UNPACK = {".zip": unpack_zip, ".7z": unpack_7z, ".rar": unpack_rar}


if __name__ == "__main__":
    config = Config()
    import_packs(config.packs_folder, config.catalog_sources_path)
