"""Which requests go to the many-lane code writer (codelanes.wanted). Needs nothing running.
py tests/test_code_lanes_wanted.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
import codelanes

CASES = [
    # the demos of docs/MULTILANE-CODE.md: many separate functions
    ("Write an html/css/js page that shows 32 animated canvas effect functions", "javascript"),
    ("Write an html/css/js page that shows 64 animated canvas effect functions - invent a varied set: space, nature", "javascript"),
    ("Write an html/css/js arcade page with 12 playable mini-game functions: paddle tennis, snake, brick breaker", "javascript"),
    ("Write an html/css/js analytics dashboard page with 12 chart functions that each draw animated sample data", "javascript"),
    ("Write an html/css/js generative art gallery page with 12 generative art functions: Mondrian grid, Truchet tiles", "javascript"),
    ("Write an html/css/js page with 10 physics simulation functions, each animating in its own canvas card", "javascript"),
    ("Write html/css/js page, that features demo of 20 functions for working with text: slugify, palindromes", "javascript"),
    ("Write a Python utility module with 20 functions for working with text: slugify, palindromes, word counts", "python"),
    # one program whose functions are parts of it: one page, one lane
    ("create a playable html/css/js game of tetris... implement at least 10 different animated rotation effects "
     "(as separate functions) and randomly select them during the game", None),
    ("Build a snake game in javascript with 5 helper functions for the collision checks", None),
    ("Write a markdown editor in JavaScript, with 8 functions for the toolbar buttons", None),
    # asked about, not asked for
    ("What are 5 functions of the liver?", None),
    ("What are the 4 functions of a programming language compiler?", None),
]

bad = 0
for q, want in CASES:
    got = codelanes.wanted(q)
    ok = got == want
    bad += not ok
    print(("PASS" if ok else "FAIL"), repr(got), "-", q[:90])
print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
