"""Answer the Settings panel, and keep the size and frame rate picked for the next version."""

from clipflow.core.project_folder import settings_file
from clipflow.live.edits import edit_format
from clipflow.live.edits import projects as live_projects
from clipflow.live.edits.versions import session_files
from clipflow.live.requirements import requirements
from clipflow.setup import agents, api_keys, removal, settings, taste


class SettingsRequests:
    """Read and change settings, keys and models of ClipFlow, and the format of the edit on screen."""

    def __init__(self, session):
        self.session = session

    def page(self, *, defer_checks=False):
        rows = settings.describe()
        size, rate, _ = self.newest()
        rows += [edit_format.setting(edit_format.chosen(self.session.folder, self.session.viewed), size),
                 edit_format.rate_setting(edit_format.chosen_rate(self.session.folder, self.session.viewed), rate)]
        folder = self.session.folder
        result = dict(settings=rows, agent=agents.codex_status(settings.KEYS), claude=agents.claude_status(folder),
                      gemini=agents.gemini_status(folder),
                      memory=taste.describe(), file=str(settings_file()))
        if not defer_checks:
            result.update(self.checks(rows))
        return result

    @staticmethod
    def checks(rows):
        """Inspect tools and credentials separately from the editable settings."""
        return dict(features=settings.features(rows), keys=api_keys.describe(),
                    key_store=api_keys.store_name(), requirements=requirements())

    def change(self, request):
        if (key := request["key"]) in ("size", "fps"):
            read = edit_format.parse if key == "size" else edit_format.parse_rate
            changed = self.format({key: read(request["value"]) if request.get("value") else None})
            return dict(self.page(), saved=key, format=changed)
        settings.save(request["key"], request.get("value") or "")
        return dict(self.page(), saved=request["key"])

    def api_key(self, request):
        """Save a key, or remove it when no value is given."""
        if request.get("value"):
            api_keys.save(request["key"], request["value"])
            return dict(self.page(), saved_key=request["key"])
        api_keys.remove(request["key"])
        return dict(self.page(), removed_key=request["key"])

    def newest(self):
        """Return size, rounded frame rate and navigation from one snapshot of the listing."""
        versions = session_files(self.session.folder, self.session.viewed) if self.session.folder.is_dir() else {}
        if not versions:
            return None, None, {}
        revision, path = next(reversed(versions.items()))
        clock, info = self.session.load(revision, path)
        return clock.size, round(clock.fps), info

    def wanted(self) -> dict:
        """The picked size and frame rate, each None once the newest version has it."""
        size = edit_format.chosen(self.session.folder, self.session.viewed)
        rate = edit_format.chosen_rate(self.session.folder, self.session.viewed)
        if size or rate:
            current, fps, _ = self.newest()
            size, rate = size if size != current else None, rate if rate != fps else None
        return dict(size=size, fps=rate)

    def format(self, request):
        """Keep the picked size or rate with the edit, or drop it for None; the agent's next render reads it."""
        reframe = False
        if "fps" in request:
            edit_format.choose_rate(self.session.folder, request["fps"], self.session.viewed)
        elif request["size"] is None:
            edit_format.clear(self.session.folder, self.session.viewed)
        else:
            now, _, info = self.newest()
            size = tuple(request["size"])
            if now is None:
                edit_format.record(self.session.folder, size)
            else:
                reframe = edit_format.choose(self.session.folder, size, now, self.session.viewed, info)
        seen = live_projects.agent_seen(self.session.folder)
        return dict(wanted=self.wanted(), reframe=reframe, working=live_projects.working(seen))

    def remove_model(self, request):
        return dict(removed_model=removal.remove(request["model"]), model=request["model"], **self.page())

    def move_agent_values(self):
        return dict(self.page(), moved=settings.move_agent_values())
