"""Build the frozen evaluation dataset from manually reviewed source ranges."""

import json
from pathlib import Path

from app.analysis.repository_index import load_registry
from app.indexing.vector_store import CodeVectorStore


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "dataset.json"

REPOSITORY_NAMES = {
    "flask": "flask",
    "web": "Web-Scraping-API",
}


def ref(path, symbol, start, end):
    return {
        "file_path": path,
        "symbol": symbol,
        "start_line": start,
        "end_line": end,
    }


RAW_QUESTIONS = [
    {
        "question_id": "FL-01",
        "repository": "flask",
        "question": "What is Flask's WSGI request lifecycle, including the exception path and guaranteed cleanup?",
        "reference_answer": "Flask creates a request context, pushes it, and calls full_dispatch_request. An Exception escaping that call is passed to handle_exception; other BaseException values are re-raised. The response is then invoked as a WSGI application. The finally block can preserve the context for the debugger, optionally suppresses an ignored error for teardown, and always pops the context.",
        "refs": [
            ref("src/flask/app.py", "Flask.wsgi_app", 1592, 1616),
            ref("src/flask/app.py", "Flask.full_dispatch_request", 992, 1019),
        ],
    },
    {
        "question_id": "FL-02",
        "repository": "flask",
        "question": "When does Flask match a URL and invoke a view, and how is automatic OPTIONS handled?",
        "reference_answer": "The context push opens the session and then matches the request URL through the URL adapter. During dispatch, a stored routing exception is raised first. If the matched rule requests automatic OPTIONS and the method is OPTIONS, Flask returns its generated OPTIONS response; otherwise it calls the endpoint's view function with the matched view arguments through ensure_sync.",
        "refs": [
            ref("src/flask/ctx.py", "AppContext.push", 416, 444),
            ref("src/flask/app.py", "Flask.dispatch_request", 966, 990),
        ],
    },
    {
        "question_id": "FL-03",
        "repository": "flask",
        "question": "What processing surrounds normal view dispatch in full_dispatch_request?",
        "reference_answer": "It marks the first request as received, sends request_started, runs preprocess_request, and dispatches only if preprocessing returns None. Exceptions from this work are passed to handle_user_exception. The resulting return value or handled exception is always passed to finalize_request.",
        "refs": [
            ref("src/flask/app.py", "Flask.full_dispatch_request", 992, 1019),
        ],
    },
    {
        "question_id": "FL-04",
        "repository": "flask",
        "question": "How does Flask distinguish a handled HTTP exception from an unhandled application exception?",
        "reference_answer": "handle_user_exception forwards an HTTPException to handle_http_exception unless configured to trap it; a suitable registered handler is invoked, while no handler causes the exception to be re-raised. An exception escaping dispatch reaches handle_exception, which sends got_request_exception, re-raises when propagation is enabled, or logs it and creates an InternalServerError carrying the original exception. A 500 handler may handle that response before finalization.",
        "refs": [
            ref("src/flask/app.py", "Flask.handle_user_exception", 865, 895),
            ref("src/flask/app.py", "Flask.handle_exception", 897, 948),
            ref("src/flask/app.py", "Flask.handle_http_exception", 830, 863),
        ],
    },
    {
        "question_id": "FL-05",
        "repository": "flask",
        "question": "Which view return values does Flask accept, and what happens for None or an invalid tuple?",
        "reference_answer": "make_response accepts strings, bytes, iterators, dicts, lists, Flask Response objects, compatible Werkzeug responses, WSGI callables, and supported tuples. Two-tuples distinguish status from headers by the second value's type; three-tuples are body/status/headers. Other tuple lengths raise TypeError, as does a None body. Dicts and lists become JSON responses, while strings, bytes, and iterators are passed to the response class.",
        "refs": [
            ref("src/flask/app.py", "Flask.make_response", 1224, 1364),
        ],
    },
    {
        "question_id": "FL-06",
        "repository": "flask",
        "question": "How does Flask finalize a normal response, including after-request callbacks and session persistence?",
        "reference_answer": "finalize_request converts the view result with make_response, runs process_response, and sends request_finished. process_response runs context-local after-request callbacks, then blueprint and app callbacks in reverse registration order, and saves the session unless it is a null session. If response processing fails while already handling an error, finalize_request logs that secondary failure and returns the response it already has.",
        "refs": [
            ref("src/flask/app.py", "Flask.finalize_request", 1021, 1051),
            ref("src/flask/app.py", "Flask.process_response", 1394, 1418),
        ],
    },
    {
        "question_id": "FL-07",
        "repository": "flask",
        "question": "How does Flask's secure-cookie session interface load and save a session?",
        "reference_answer": "It builds a URLSafeTimedSerializer from SECRET_KEY_FALLBACKS followed by the current secret key, with the configured salt, serializer, key derivation, and digest. On request it reads the named cookie, returns an empty session if absent, loads it with the permanent-session lifetime as max_age, and treats BadSignature as an empty session. Saving adds Vary: Cookie when accessed, deletes a modified empty session cookie, otherwise signs the session data and sets a cookie using configured attributes.",
        "refs": [
            ref("src/flask/sessions.py", "SecureCookieSessionInterface.get_signing_serializer", 303, 321),
            ref("src/flask/sessions.py", "SecureCookieSessionInterface.open_session", 323, 335),
            ref("src/flask/sessions.py", "SecureCookieSessionInterface.save_session", 337, 385),
        ],
    },
    {
        "question_id": "FL-08",
        "repository": "flask",
        "question": "How does App.add_url_rule normalize HTTP methods and prevent endpoint view replacement?",
        "reference_answer": "If no endpoint is given, Flask derives it from the view function. Methods come from an explicit option, the view's methods attribute, or default to GET; a string is rejected, and method names are uppercased. Required methods are added, and automatic OPTIONS is chosen from the view/config unless specified. Flask creates and adds the URL rule, then raises AssertionError if the endpoint already maps to a different view function.",
        "refs": [
            ref("src/flask/sansio/app.py", "App.add_url_rule", 606, 662),
        ],
    },
    {
        "question_id": "FL-09",
        "repository": "flask",
        "question": "What happens when an application registers a blueprint, including route prefixes and deferred setup?",
        "reference_answer": "App.register_blueprint delegates to Blueprint.register. Registration chooses a qualified name and rejects a duplicate name, stores the blueprint, creates setup state, optionally adds its static route, merges blueprint callbacks on first registration, and executes deferred functions with that state. It then registers nested blueprints after composing their URL prefixes and subdomains. BlueprintSetupState.add_url_rule combines the prefix and prefixes endpoint names with the blueprint's qualified name before adding the rule to the app.",
        "refs": [
            ref("src/flask/sansio/app.py", "App.register_blueprint", 571, 596),
            ref("src/flask/sansio/blueprints.py", "Blueprint.register", 273, 377),
            ref("src/flask/sansio/blueprints.py", "BlueprintSetupState.add_url_rule", 87, 116),
        ],
    },
    {
        "question_id": "FL-10",
        "repository": "flask",
        "question": "What does pushing and popping an AppContext do, including nested pushes and request teardown?",
        "reference_answer": "push increments a nesting count and, on the first push, activates the context and sends appcontext_pushed. For a request context it opens the session and matches the request URL. pop rejects inactive or non-current contexts, decrements the count, and defers cleanup until the final pop. Cleanup invokes request teardown, closes the request, invokes app teardown, resets the context variable, sends appcontext_popped, and then raises collected teardown errors.",
        "refs": [
            ref("src/flask/ctx.py", "AppContext.push", 416, 444),
            ref("src/flask/ctx.py", "AppContext.pop", 446, 504),
        ],
    },
    {
        "question_id": "WS-01",
        "repository": "web",
        "question": "What validation does GET /scrape perform, and what error does it return for an unsupported method?",
        "reference_answer": "scrape_data first requires the URL to start with http:// or https://, otherwise it raises HTTPException 400 with a URL-scheme message. It dispatches case-insensitively to scrape_static or scrape_dynamic. Any other method raises HTTPException 400 stating that only static or dynamic is valid.",
        "refs": [
            ref("app/api/endpoints.py", "scrape_data", 8, 22),
        ],
    },
    {
        "question_id": "WS-02",
        "repository": "web",
        "question": "What does the static scraper extract and return?",
        "reference_answer": "scrape_static performs requests.get with DEFAULT_HEADERS, raises for unsuccessful HTTP statuses, parses response.content with BeautifulSoup's html.parser, and gathers stripped non-empty text from all h2 elements. Its success object contains status, original URL, method='static', the heading count, and the headings list.",
        "refs": [
            ref("app/core/scraper.py", "scrape_static", 17, 40),
        ],
    },
    {
        "question_id": "WS-03",
        "repository": "web",
        "question": "How does scrape_static translate network/status failures versus unexpected failures?",
        "reference_answer": "A requests.exceptions.RequestException, including connection or raise_for_status failures, is converted into HTTPException 400 with a detail containing the URL and exception. Any other Exception is converted into HTTPException 500 with an unexpected-static-scraping detail.",
        "refs": [
            ref("app/core/scraper.py", "scrape_static", 17, 48),
        ],
    },
    {
        "question_id": "WS-04",
        "repository": "web",
        "question": "How does the dynamic scraper load a page and determine its successful response?",
        "reference_answer": "It installs a Chrome driver, configures headless-new, no-sandbox, and disable-dev-shm-usage options, creates webdriver.Chrome, sets a five-second implicit wait, and navigates to the URL. It parses driver.page_source and reads the title element's text. Success returns status, URL, method='dynamic', and page_title.",
        "refs": [
            ref("app/core/scraper.py", "scrape_dynamic", 50, 73),
        ],
    },
    {
        "question_id": "WS-05",
        "repository": "web",
        "question": "What dynamic-scraping errors are mapped to HTTP statuses, and is the browser always closed?",
        "reference_answer": "WebDriverException becomes HTTP 500, TimeoutException becomes HTTP 408, and other exceptions become HTTP 500. The finally block calls driver.quit() when driver is truthy. However, driver is assigned only after driver-manager installation and webdriver.Chrome construction; if either fails before assignment, evaluating driver in finally can raise UnboundLocalError and mask the intended HTTPException.",
        "refs": [
            ref("app/core/scraper.py", "scrape_dynamic", 50, 85),
        ],
    },
    {
        "question_id": "WS-06",
        "repository": "web",
        "question": "Trace the API's static scrape path from the endpoint to the response payload.",
        "reference_answer": "GET /scrape invokes scrape_data. After checking the URL scheme and method, the static branch calls scrape_static(url). That function fetches the page with DEFAULT_HEADERS, validates the HTTP response, parses HTML, extracts non-empty h2 text, and returns a success payload with the URL, static method, count, and headings list.",
        "refs": [
            ref("app/api/endpoints.py", "scrape_data", 8, 22),
            ref("app/core/scraper.py", "scrape_static", 17, 40),
        ],
    },
    {
        "question_id": "WS-07",
        "repository": "web",
        "question": "Trace the dynamic API path and identify what content it returns from the browser.",
        "reference_answer": "scrape_data selects the dynamic branch when method.lower() equals dynamic, then calls scrape_dynamic(url). The scraper drives Chrome to the URL, obtains page_source, parses it, reads the title text, and returns only the successful page title along with URL, status, and method; it does not return the full page or headings.",
        "refs": [
            ref("app/api/endpoints.py", "scrape_data", 8, 22),
            ref("app/core/scraper.py", "scrape_dynamic", 50, 73),
        ],
    },
    {
        "question_id": "WS-08",
        "repository": "web",
        "question": "What is the behavioral difference between static and dynamic scraping in this codebase?",
        "reference_answer": "Static mode uses requests.get and BeautifulSoup on the HTTP response body, extracting non-empty h2 text and returning a heading count/list. Dynamic mode uses headless Selenium Chrome with an implicit wait, parses the rendered page source, and returns the page title only. Their response schemas and failure handling differ.",
        "refs": [
            ref("app/core/scraper.py", "scrape_static", 17, 48),
            ref("app/core/scraper.py", "scrape_dynamic", 50, 85),
        ],
    },
    {
        "question_id": "WS-09",
        "repository": "web",
        "question": "How is the FastAPI application started when main.py is executed directly?",
        "reference_answer": "The __main__ block calls uvicorn.run with the import string app.api.endpoints:app, binds to 0.0.0.0 on port 8000, and enables reload=True. The FastAPI instance itself is declared in app/api/endpoints.py.",
        "refs": [
            ref("main.py", "<module>", 1, 10),
            ref("app/api/endpoints.py", "<module>", 6, 6),
        ],
    },
    {
        "question_id": "WS-10",
        "repository": "web",
        "question": "What happens if the dynamic page has no title element?",
        "reference_answer": "soup.find('title') returns None, so accessing .text raises AttributeError. That is caught by the general Exception handler in scrape_dynamic and converted to HTTPException 500 with an unexpected-dynamic-scraping detail. The finally block then attempts to quit the driver if it was initialized.",
        "refs": [
            ref("app/core/scraper.py", "scrape_dynamic", 63, 85),
        ],
    },
]


def _chunk_overlaps(chunk, source_ref):
    metadata = chunk.get("metadata") or chunk
    return (
        metadata.get("file_path", "").replace("\\", "/")
        == source_ref["file_path"]
        and int(metadata.get("end_line", 0)) >= source_ref["start_line"]
        and int(metadata.get("start_line", 0)) <= source_ref["end_line"]
    )


def prepare() -> dict:
    registry = {
        item["name"]: item
        for item in load_registry()["repositories"]
    }
    chunks_by_repo = {}
    output = {
        "schema_version": 1,
        "ground_truth_basis": "Questions and answers manually prepared from the checked-out source files; CodeLens retrieval and generated answers were not used.",
        "questions": [],
    }
    for raw in RAW_QUESTIONS:
        repo = registry[REPOSITORY_NAMES[raw["repository"]]]
        repo_id = repo["repository_id"]
        if repo_id not in chunks_by_repo:
            chunks_by_repo[repo_id] = CodeVectorStore(repo_id).get_chunks()
        source_root = ROOT / "data" / repo_id
        if not source_root.exists():
            source_root = ROOT / "data" / repo["name"]
        expected = []
        source_refs = []
        for source_ref in raw["refs"]:
            source_path = (source_root / source_ref["file_path"]).resolve()
            if source_root.resolve() not in source_path.parents:
                raise ValueError(f"Unsafe dataset path: {source_ref['file_path']}")
            lines = source_path.read_text(encoding="utf-8").splitlines()
            start = source_ref["start_line"]
            end = min(source_ref["end_line"], len(lines))
            stored_ref = {
                **source_ref,
                "source_excerpt": "\n".join(lines[start - 1:end]),
            }
            source_refs.append(stored_ref)

            candidates = [
                chunk for chunk in chunks_by_repo[repo_id]
                if _chunk_overlaps(chunk, source_ref)
            ]
            if source_ref["symbol"] != "<module>":
                symbol = source_ref["symbol"].casefold()
                candidates = [
                    chunk for chunk in candidates
                    if (
                        str((chunk.get("metadata") or {}).get("name", "")).casefold()
                        == symbol
                        or str((chunk.get("metadata") or {}).get("name", "")).casefold().endswith(
                            "." + symbol
                        )
                    )
                ]
            if not candidates:
                raise ValueError(
                    "No indexed chunks map to source reference "
                    f"{repo['name']}:{source_ref['file_path']}:{start}-{end} "
                    f"({source_ref['symbol']})."
                )
            for chunk in candidates:
                metadata = chunk.get("metadata") or chunk
                expected.append({
                    "chunk_id": chunk["chunk_id"],
                    "file_path": metadata["file_path"].replace("\\", "/"),
                    "symbol": metadata.get("name", source_ref["symbol"]),
                    "source_start_line": start,
                    "source_end_line": end,
                    "chunk_start_line": int(metadata["start_line"]),
                    "chunk_end_line": int(metadata["end_line"]),
                })

        deduplicated = {}
        for item in expected:
            deduplicated[item["chunk_id"]] = item
        output["questions"].append({
            "question_id": raw["question_id"],
            "repository_name": repo["name"],
            "repository_id": repo_id,
            "question": raw["question"],
            "reference_answer": raw["reference_answer"],
            "source_references": source_refs,
            "expected_chunks": list(deduplicated.values()),
        })

    counts = {}
    for question in output["questions"]:
        counts[question["repository_name"]] = counts.get(question["repository_name"], 0) + 1
    if len(output["questions"]) != 20 or sorted(counts.values()) != [10, 10]:
        raise ValueError(f"Dataset must contain 10 questions per repository: {counts}")
    OUT.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "dataset": str(OUT),
        "questions": len(output["questions"]),
        "questions_per_repository": counts,
        "expected_chunk_mappings": sum(
            len(question["expected_chunks"]) for question in output["questions"]
        ),
    }, indent=2))
    return output


if __name__ == "__main__":
    prepare()
