# Repeatable Python renders

Save the script and its helpers in the editing workspace. Exclude credentials. Import `EditSources` from `clipflow.sdk` and initialize `sources = EditSources(".", __file__, fps=24)` from the workspace root.

Define a top-level `draw(n)` that returns a BGR uint8 frame for any requested output frame. Guard the render call with `if __name__ == "__main__":` so workers can import the script safely.

```python
if __name__ == "__main__":
    sources.render(draw, 240, "output/demo/v2.mp4", cuts=[90], together=[(84, 96)])
    sources.finish("output/demo/v2.mp4")
```

Use `together` for frames that depend on each other. For a revision write a new destination, set `base` to the previous render and pass all affected ranges in `changed`. Use `changed=[]` for audio alone. Omit `changed` if the whole picture might change.
