# Custom Video Endpoints Design

## Goal

Let users add their own AI video-generation endpoints (for example OpenRouter, Google Flow, or Grok) instead of choosing only from the fixed video source dropdown. Each endpoint is used like a built-in video source: each script segment's text is the prompt, and the generated clip is used as normal footage.

## Scope

In scope:

- A stored list of named custom video endpoints, editable in WebUI settings and in `config.toml`.
- One built-in request/response format at first: OpenAI-compatible video API.
- One dropdown entry per endpoint in the video source selector.
- Validation before a task starts, and masked API keys in the UI.

Out of scope (follow-up work):

- Other formats (for example Google Flow or Grok). Each will be added as its own format module after its real API documentation is checked.
- A user-written request template or response JSON mapping.
- Changes to the public `/videos` API request schema beyond accepting the new `custom:<name>` source value.

## Configuration

Endpoints are stored as a list of tables in `config.toml`:

```toml
[[custom_video_endpoints]]
name = "openrouter-video"
base_url = "https://openrouter.ai/api/v1"
api_key = ""
model = "<model-id>"
format = "openai_compatible"
```

- `name` is unique and is used in the dropdown and in the source value `custom:<name>`.
- `format` must match a registered format name. Unknown formats fail validation.
- WebUI settings add, edit, and delete entries and write them back to the same list.

## Components

1. **`app/services/custom_video.py` (new).** Holds the endpoint dataclass, the format registry, and the OpenAI-compatible client. The client submits a job to `POST {base_url}/videos`, polls the job status, and downloads the result. It has no UI code and is testable with mocked HTTP.
2. **`app/services/material.py` (edit).** Adds a `custom:<name>` branch next to the existing per-provider download functions. Each segment's text is the prompt. Saving uses the existing retry helper.
3. **`app/config/config.py` (edit) and `config.example.toml`.** Load and validate the endpoint list, and document the format.
4. **`webui/Main.py` (edit).** Adds the endpoint settings section, one dropdown entry per endpoint, and the pre-task validation checks.

## Data Flow

1. The user selects an endpoint, so task params carry `custom:<name>`.
2. `material.py` calls the client once per script segment.
3. Clips are saved to the task's temp folder.
4. The existing render pipeline uses them as normal footage.

## Error Handling

- Missing name, base URL, API key, model, or unknown format is reported before the task starts.
- A failed segment reports the endpoint name and segment index. Each HTTP call has a timeout.
- Failed downloads use the existing retry helper.

## Testing

Focused unit tests with mocked HTTP, placed in existing test files:

- Client: submit, poll, and download paths, plus a failed job.
- Config: parsing and validation of the endpoint list, including unknown format.
- Source list: each endpoint appears once in the dropdown options.

## Open Items

- The exact OpenAI-compatible video request fields (model, size, duration) are confirmed against the existing `ofox` client during planning.
