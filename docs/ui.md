# UI rules

These apply to every interface in this project, not just the current one.

## The rule

**Simple, modern, functional, and it tells the user what to do next.**

Someone who has not read the docs should be able to open the page and work out
the job from the screen alone.

## What that means in practice

**One obvious next action.** Every screen has a single primary button. Everything
else is quieter. If the user has to decide what to click, the screen has failed.

**Show the stage.** The work is a pipeline, so the UI says where the user is in
it and what remains. Never a bare screen with no indication of progress.

**Empty states teach.** A page with nothing on it explains what to put there and
how, rather than showing an empty list.

**Say what happened, in words.** "Inpainting 3 of 12" beats a spinner.
Failures name the cause and the fix, not a status code.

**Nothing silent and nothing lost.** Long work reports progress. Painted masks
and crops survive a reload, a re-run, and a crash.

**Destructive actions look destructive** and are reversible where possible.

**Readable at a glance.** Dark theme, high contrast, generous spacing, one accent
colour used only for the primary action and the current state. No decoration
that carries no information.

**Keyboard for anything repeated.** Shortcuts are shown on screen, not hidden in
documentation.

## What to avoid

Modal dialogs for routine work. Hidden state. Jargon from the codebase leaking
into labels — the user sees "damage" and "keep", not "region mask" and "protect
mask". Progress bars that do not correspond to real progress. Any control whose
effect cannot be guessed before clicking it.
