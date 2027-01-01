# Rudy

Rudy is a small, opt-in expression check-in and chat application. A FastAPI
backend runs a YOLO expression classifier and a LangGraph agent. An `anger` or
`angry` prediction with at least 60% confidence triggers an OpenAI chat response;
other predictions do not. Users can also send chat messages directly. The graph
stores checkpoints in PostgreSQL, alongside users, sessions, chat history,
memories and skills. Saved memories and skills are included as context for
that user's responses.

Set `TRIGGER_EXPRESSIONS` to a comma-separated list of classifier labels and
`EXPRESSION_THRESHOLD` to a confidence between 0 and 1 to change the trigger.

## Run with Docker Compose

1. Copy `.env.example` to `.env`. Set `OPENAI_API_KEY` and a strong,
   URL-safe `POSTGRES_PASSWORD` (letters, numbers, `_` and `-`).
2. Put your own **YOLO classification** weights at `models/expression.pt`.
   They must be trained for facial expressions and include an `anger` or
   `angry` class. A general object-detection model will not work. The image
   supplied to the classifier is the whole camera frame, so frame your face
   as expected by your model.
3. Run `docker compose up --build` and open <http://localhost:8000>.
   Register, start the camera, and press **Check expression** to analyze a
   snapshot. A separate snapshot is sent only when the button is pressed.

Images are processed locally by the backend and are not saved or sent to
OpenAI. Chat history, saved context, and the predicted expression when it
triggers a check-in are sent to OpenAI. Camera predictions are uncertain and
are not a diagnosis. Camera access requires localhost or HTTPS.

PostgreSQL data persists in the `postgres_data` volume. The app creates its
tables and LangGraph checkpoint tables at startup. Deleting the volume deletes
all stored data. The model weights are mounted read-only and are not included
in the repository. Ultralytics is distributed under AGPL-3.0 or a commercial
license; review its licensing before deployment.

The Compose setup is intended for local development. Before public deployment,
use HTTPS, set `COOKIE_SECURE=true`, add rate limiting and appropriate
authentication and operational controls, and protect database credentials.

## Tests

Install the project dependencies, then run `python -m unittest discover -s tests`.
Tests mock the classifier and OpenAI and do not require a database or API key.