"""Answer the Library panel: lists, previews, footage and search by meaning."""

from collections import OrderedDict
from pathlib import Path
from typing import Callable, Optional

from clipflow.core.workspace import VIDEO_SUFFIXES
from clipflow.live.library import library_data, library_previews
from clipflow.live.library.footage import footage
from clipflow.live.library.library_previews import thumbnail


class LibraryRequests:
    """List and preview what the edit on screen can use.

    Attributes:
        assets: Effects, overlays and sounds of the workspace.
        clips: Recent moving previews; each holds two short RGB clips.
    """

    def __init__(self, session):
        self.session = session
        self.assets = library_data.Library(session.base)
        self.meaning = library_data.Meaning(session.base)
        self.clips: OrderedDict = OrderedDict()

    def page(self, request: dict) -> dict:
        """List one Library tab. A `meaning` request also puts the closest matches by meaning first."""
        category, query = request.get("category") or "effects", request.get("query") or ""
        group = request.get("group", "")
        if category == "media":
            return dict(self._media(query, group, request.get("revision")), category=category)
        for source in library_data.BROWSE.get(category, (category,)) if request.get("refresh") else ():
            if source != "transitions":  # Read together with the effects.
                self.assets.listing(source, refresh=True)
        closest, note = (), ""
        if request.get("meaning") and query and category != "audio_effects" and group != library_data.AUDIO_EFFECT_GROUP:
            try:
                closest = self.meaning.search(category, query)
                note = "" if closest or category != "audio" else "Search by meaning starts after the agent's first sound search."
            except Exception as error:  # The words still found something.
                note = f"Found by name only: {str(error)[:160] or type(error).__name__}"
        page = self.assets.page(category, query, offset=int(request.get("offset", 0)), group=group, closest=closest)
        return dict(page, category=category, note=note)

    def item(self, request):
        if request["category"] == "footage":
            return self._footage_item(request["item"], use_tile=bool(request.get("use_tile")))
        return library_previews.preview(self.assets, request["category"], request["key"], self.session.tmp / "library")

    def _media(self, query: str, group: str, revision: Optional[str]) -> dict:
        """List the shots and songs the edit on screen works with."""
        rows = footage(self.session.base, self.session.folder, self.session.viewed, revision=revision)
        groups = list(dict.fromkeys(row["group"] for row in rows))
        words = query.casefold().split()
        shown = [row for row in rows if (not group or row["group"] == group)
                 and all(word in f"{row['title']} {row['meta']}".casefold() for word in words)]
        empty = ("" if shown else f"Nothing matches '{query}'." if words else "Nothing here. Try All." if group
                 else "No videos known for this edit yet.")
        return dict(items=shown, total=len(shown), groups=groups, empty=empty, offset=0, limit=max(1, len(shown)))

    def _footage_item(self, item: dict, *, use_tile: bool = False) -> dict:
        """Prepare one listed shot or song for playing."""
        path = Path(item["path"])
        if item["kind"] == "music":
            return dict(item, image=str(library_previews.waveform(path, self.session.tmp / "library")), play="audio", media=str(path))
        image = item.get("thumb") if use_tile else self.shot_image(item)
        return dict(item, image=image, play="video", media=str(path),
                    span=(item["start"], item["end"]) if item["end"] else None)

    def shot_image(self, request):
        at = request["start"] + (request["end"] - request["start"]) / 2 if request.get("end") else None
        return str(thumbnail(Path(request["path"]), self.session.tmp / "thumbs", width=320, at=at))

    def card_image(self, item):
        """Return a small picture of one listed overlay or scene, or None."""
        try:
            path = Path(item["path"])
            if item["kind"] == "image":
                return str(path)
            if path.suffix.lower() in VIDEO_SUFFIXES and path.is_file():
                return str(thumbnail(path, self.session.tmp / "thumbs", width=128))
        except Exception:
            pass
        return None

    def motion(self, category: str, key: str, shot: bool = False, *, compact: bool = False,
                cancelled: Optional[Callable[[], bool]] = None) -> dict:
        """Play an effect, transition or overlay on the built-in clip: plain and treated frames, kept for the last few."""
        sample = ("sample", compact)
        if sample not in self.clips:
            self.clips.clear()
            self.clips[sample] = library_previews.sample_source(compact)
        frames, cut, fps = self.clips[sample]
        item = self.assets.find(category, key)
        cache_key: tuple = (category, key, shot)
        if category == "overlays":
            info = Path(item["path"]).stat()
            cache_key += (item["path"], info.st_mtime_ns, info.st_size)
        if cache_key not in self.clips:
            if category == "overlays":
                made = library_previews.overlay_motion(Path(item["path"]), frames)
            else:
                made = library_previews.motion(self.session.base, key, frames, cut, shot=shot, cancelled=cancelled)
            self.clips[cache_key] = made
            while len(self.clips) > 5:  # The sample and four effects, about 30 MB each.
                oldest = next(k for k in self.clips if k != sample)
                self.clips.pop(oldest)
        self.clips.move_to_end(cache_key)
        plain, treated = self.clips[cache_key]
        return dict(key=key, fps=fps, plain=plain, treated=treated)
