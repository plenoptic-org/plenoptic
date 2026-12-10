#!/usr/bin/env python3
import ast
import pathlib
import re
import sys


def get_docstrings(tree_body):
    docstrings = []
    for node in tree_body:
        try:
            doc = ast.get_docstring(node)
        except TypeError:
            doc = None
        if doc is not None:
            docstrings.append((node.name, doc))
    return docstrings


paths = []
for p in sys.argv[1:]:
    p = pathlib.Path(p)
    if p.is_dir():
        p = list(p.glob("**/*.py"))
    elif p.suffix == ".py":
        p = [p]
    else:
        p = []
    paths.extend(p)

plots = []
contexts_reset = []
contexts_close_figs = []
open_blanks = []
close_blanks = []
indent_levels = []
save_videos = []
video_directives = []

for p in paths:
    with open(p) as f:
        tree = ast.parse(f.read())
    docstrings = get_docstrings(tree.body)
    for name, doc in docstrings:
        # grab correct plot directive and some common misspellings
        if not (plot := re.findall(r"^\.?\.? ?plot:?:?$", doc, flags=re.MULTILINE)):
            continue
        if any([match != ".. plot::" for match in plot]):
            plots.append((p, name))
        # grab line after plot directive
        context = re.findall(r"^\.?\.? ?plot:?:?$\n(.*)$", doc, flags=re.MULTILINE)
        if context[0] != "  :context: reset":
            contexts_reset.append((p, name))
        if any([match != "  :context: close-figs" for match in context[1:]]):
            contexts_close_figs.append((p, name))
        # grab all such that the line after the context line is blank
        blank = re.findall(r"^\.?\.? ?plot:?:?$\n.*\n\n", doc, flags=re.MULTILINE)
        if len(plot) != len(blank):
            open_blanks.append((p, name))
        # grab all that have sequence of correctly-indented blocks following a
        # blank line
        blank = re.findall(
            r"^\.?\.? ?plot:?:?$\n.*\n\n?(  .*\n)+\n", doc, flags=re.MULTILINE
        )
        # and those that end with the end of file
        blank += re.findall(r"\.?\.? ?plot:?:?\n.*\n\n?(\n  .*)+$", doc)
        if len(plot) != len(blank):
            close_blanks.append((p, name))
        n_indent = re.findall(
            r"^\.?\.? ?plot:?:?$\n.*\n\n?( *)>>>", doc, flags=re.MULTILINE
        )
        if any([match != "  " for match in n_indent]):
            indent_levels.append((p, name))
        # grab lines where we save something that looks like a video
        save_video = re.findall(
            r"^\.?\.? ?plot:?:?$\n.*\n\n?(  .*\n)*  >>>.*save\(\"(.*)\"\)",
            doc,
            flags=re.MULTILINE,
        )
        # the above would also match e.g., met.save("test.pt"), so exclude
        # anything saved to .pt
        save_video = [v[1] for v in save_video if not v[1].endswith(".pt")]
        if not all([v.endswith(".gif") for v in save_video]):
            save_videos.append((p, name))
        re_str = (
            r"^\.?\.? ?plot:?:?$\n.*\n\n?(  .*\n)*  >>>.*save\(\"(.*)\"\)\n\n"
            r"\.\. image:: \2"
        )
        video_directive = re.findall(
            re_str,
            doc,
            flags=re.MULTILINE,
        )
        if len(save_video) != len(video_directive):
            video_directives.append((p, name))


if (
    plots
    or contexts_reset
    or contexts_close_figs
    or open_blanks
    or close_blanks
    or save_videos
    or video_directives
    or indent_levels
):
    print(
        "Errors found! Note that if a function fails multiple checks, you should fix "
        "the first errors first, as they may interfere with later checks.\n"
    )
    if plots:
        print("The following docstrings appear to misspell the plot directive:")
        for p, name in plots:
            print(f"{p}:{name}")
        print()
    if contexts_reset:
        print(
            "The following docstrings' first plot directive doesn't have properly-"
            "indented (note spaces!) `  :context: reset`:"
        )
        for p, name in contexts_reset:
            print(f"{p}:{name}")
        print()
    if contexts_close_figs:
        print(
            "The following docstrings' second through final plot directives don't have "
            "properly-indented (note spaces!) `  :context: close-figs`:"
        )
        for p, name in contexts_close_figs:
            print(f"{p}:{name}")
        print()
    if open_blanks:
        print(
            "The following docstrings appear to have plot directives without a blank"
            " newline after context line:"
        )
        for p, name in open_blanks:
            print(f"{p}:{name}")
        print()
    if close_blanks:
        print(
            "The following docstrings appear to have plot directives without a blank"
            " newline after code block:"
        )
        for p, name in close_blanks:
            print(f"{p}:{name}")
        print()
    if indent_levels:
        print(
            "The following docstrings appear to have plot directives that are "
            "mis-indented:"
        )
        for p, name in indent_levels:
            print(f"{p}:{name}")
        print()
    if save_videos:
        print(
            "The following docstrings appear to have plot directives that save a video "
            "as something other than a gif (this check may be a false positive):"
        )
        for p, name in save_videos:
            print(f"{p}:{name}")
        print()
    if video_directives:
        print(
            "The following docstrings appear to have plot directives that save a video "
            "and don't have an correctly-formatted image directive immediately after:"
        )
        for p, name in video_directives:
            print(f"{p}:{name}")
        print()
    sys.exit(1)
