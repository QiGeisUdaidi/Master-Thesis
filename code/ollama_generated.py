from pathlib import Path
import re
import time

from ollama import Client
from playwright.sync_api import sync_playwright


OLLAMA_HOST = "http://127.0.0.1:11434"



MODELS = [
    "deepseek-coder:1.3b-instruct",
    "phi4-mini:3.8b",
    "ministral-3:3b",
    "gemma3:4b",
    "deepseek-coder:6.7b-instruct",
    "ministral-3:8b",
    "qwen2.5-coder:0.5b",
    "qwen2.5-coder:1.5b",
    "qwen2.5-coder:3b",
    "qwen2.5-coder:7b",
    "llama3.2:1b",
    "llama3.2:3b",
    "llama3.1:8b",
    "codellama:7b",
    "codellama:13b",
    "gemma3:12b",
    "deepseek-coder-v2:16b",
    "qwen2.5-coder:14b",
    "phi4:14b",
    "starcoder2:15b-instruct",
    "ministral-3:14b",
]



REQUIREMENT_DIR = (
    Path.home()
    / "Desktop"
    / "requirement"
)



SCREENSHOT_ROOT = (
    Path.home()
    / "Desktop"
    / "generated_screenshots_1"
)


TEMPERATURE = 0.2

TOP_P = 0.9

NUM_PREDICT = 8192



VIEWPORT_WIDTH = 1440

VIEWPORT_HEIGHT = 900

LOAD_DELAY = 3000

PAGE_TIMEOUT = 60000



client = Client(
    host=OLLAMA_HOST
)



def check_ollama():

    print("=" * 80)
    print("Checking Ollama...")
    print("=" * 80)

    try:

        client.list()

        print(" Ollama is running")

        print(
            f" Ollama address: {OLLAMA_HOST}"
        )

    except Exception as e:

        print()
        print(" Cannot connect to Ollama.")
        print()
        print(
            "Please make sure the Ollama Windows "
            "application is running."
        )

        print()
        print(f"Error: {e}")

        raise


def get_installed_models():

    response = client.list()

    installed_models = []

    if hasattr(response, "models"):

        for model in response.models:

            model_name = (
                getattr(model, "model", None)
                or
                getattr(model, "name", None)
            )

            if model_name:

                installed_models.append(
                    model_name
                )

    elif isinstance(response, dict):

        for model in response.get(
            "models",
            []
        ):

            model_name = (
                model.get("model")
                or
                model.get("name")
            )

            if model_name:

                installed_models.append(
                    model_name
                )

    return installed_models


def check_models():

    print()
    print("=" * 80)
    print("Checking models...")
    print("=" * 80)

    installed_models = (
        get_installed_models()
    )

    print()
    print("Installed Ollama models:")

    for model in installed_models:

        print(
            f"  - {model}"
        )

    print()

    missing_models = []

    for model in MODELS:

        if model not in installed_models:

            missing_models.append(
                model
            )

    if missing_models:

        print(
            "✗ Some required models are missing:"
        )

        for model in missing_models:

            print(
                f"  - {model}"
            )

        print()

        print(
            "Please download them before "
            "starting the experiment."
        )

        print()

        for model in missing_models:

            print(
                f"ollama pull {model}"
            )

        raise RuntimeError(
            "Some configured models are not installed."
        )

    print(
        f"✓ All {len(MODELS)} models are available"
    )



def load_requirements():

    print()
    print("=" * 80)
    print("Loading requirements...")
    print("=" * 80)

    print()
    print(
        f"Requirement directory:"
    )

    print(
        REQUIREMENT_DIR
    )

    print()

    if not REQUIREMENT_DIR.exists():

        raise FileNotFoundError(
            f"""
Requirement folder does not exist:

{REQUIREMENT_DIR}
"""
        )

    txt_files = sorted(
        REQUIREMENT_DIR.glob(
            "*.txt"
        )
    )

    if not txt_files:

        raise FileNotFoundError(
            f"No .txt files found in:\n"
            f"{REQUIREMENT_DIR}"
        )

    requirements = []

    for file_path in txt_files:

        description = (
            file_path.read_text(
                encoding="utf-8-sig"
            ).strip()
        )

        if not description:

            print(
                f"⚠ Empty file skipped: "
                f"{file_path.name}"
            )

            continue

        requirements.append(
            {
                "id": file_path.stem,

                "filename":
                    file_path.name,

                "description":
                    description
            }
        )

    print(
        f"✓ Loaded "
        f"{len(requirements)} "
        f"requirements"
    )

    print()

    for item in requirements:

        print(
            f"  - {item['filename']}"
        )

    return requirements



def build_prompt(description):

    return f"""
You are an expert frontend web developer and UI designer.

Your task is to create a complete, visually designed, single-page
website according to the GUI requirement below.

Before writing the code, internally identify the required page
sections, content hierarchy, controls, and visual grouping.
Do NOT output that analysis. Output only the final HTML.

============================================================
GUI REQUIREMENT
============================================================

{description}

============================================================
IMPLEMENTATION REQUIREMENTS
============================================================

Create ONE complete, self-contained, and runnable webpage.

The webpage must:

1. Accurately implement the provided GUI requirement and include
   all important content and interface elements described in it.

2. Produce a REAL VISUAL UI, not plain or minimally styled HTML.
   The rendered result must clearly use CSS for:
   - page layout
   - visual hierarchy
   - typography
   - spacing
   - colors
   - sections
   - buttons and controls
   - cards or grouped content where appropriate

3. Use a modern, clean, professional, and visually coherent design.
   The design should look like a realistic website prototype when
   rendered in a desktop browser.

4. Include requested interface elements where applicable, such as:
   - navigation bars
   - headers and hero sections
   - sidebars
   - menus
   - dropdown menus
   - tabs
   - buttons
   - cards
   - banners
   - lists
   - tables
   - forms
   - search bars
   - dialogs
   - icons
   - footers
   - interactive components

5. Include a complete HTML document:

   <!DOCTYPE html>
   <html>
   <head>
   ...
   </head>
   <body>
   ...
   </body>
   </html>

6. Put ALL CSS inside a <style> tag in the same HTML document.
   Do NOT create separate CSS files.

7. Put ALL JavaScript inside a <script> tag in the same HTML
   document. Do NOT create separate JavaScript files.

8. The webpage must be fully self-contained.
   Do NOT depend on external files or resources that may fail to
   load during rendering, including:
   - external image URLs
   - local image file paths
   - external CSS
   - external JavaScript
   - external fonts
   - external icon libraries

   If visual graphics or icons are useful, create them with CSS,
   inline SVG, Unicode symbols, or other self-contained elements.
   Do NOT create broken <img> elements or reference files that do
   not exist.

9. Implement reasonable frontend interactions with JavaScript
   whenever the GUI requirement describes interaction.
   If backend functionality is unavailable, simulate reasonable
   frontend behavior instead of omitting the requested interface.

10. Keep the result as ONE single page.
    Do NOT create additional HTML pages or external page navigation.
    If navigation items are required, they may be represented within
    the page and may refer to sections of the same page.

11. Design primarily for a desktop viewport of 1440 x 900 pixels.

12. Make the webpage responsive so the layout remains usable at
    smaller viewport sizes.

13. Avoid obvious unfinished or default-browser presentation.
    In particular:
    - do not leave the page as unstyled headings, paragraphs,
      bullet lists, and blue hyperlinks
    - do not use default-looking buttons when styled controls are
      appropriate
    - do not leave excessive accidental empty space
    - do not allow overlapping or clipped interface elements

14. Preserve design freedom.
    Choose the specific layout, colors, typography, component style,
    and visual treatment yourself based on the GUI requirement.
    Do not invent additional pages or unrelated functionality.


IMPORTANT:

- Output ONLY raw HTML source code.
- Do NOT explain your implementation.
- Do NOT describe the HTML.
- Do NOT describe the CSS.
- Do NOT describe the JavaScript.
- Do NOT summarize the webpage.
- Do NOT provide notes.
- Do NOT output your internal planning.
- Do NOT use Markdown.
- Do NOT use Markdown code fences.
- Do NOT output ```html.
- Do NOT write anything before <!DOCTYPE html>.
- Do NOT write anything after </html>.

The response will be sent directly to a browser for rendering.
Therefore the response MUST be directly executable HTML.

Your response MUST start immediately with:

<!DOCTYPE html>

Now generate the complete webpage.
""".strip()



def clean_html(response):

    if response is None:

        raise ValueError(
            "Model returned None."
        )

    text = response.strip()

    if not text:

        raise ValueError(
            "Model returned empty output."
        )



    text = re.sub(
        r"```html\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = text.replace(
        "```",
        ""
    )


    lower_text = (
        text.lower()
    )

    doctype_position = (
        lower_text.find(
            "<!doctype html>"
        )
    )

    html_position = (
        lower_text.find(
            "<html"
        )
    )

    if doctype_position != -1:

        text = text[
            doctype_position:
        ]

    elif html_position != -1:

        text = text[
            html_position:
        ]

    else:

        raise ValueError(
            "No valid HTML document "
            "was found in model output."
        )


    lower_text = (
        text.lower()
    )

    end_position = (
        lower_text.rfind(
            "</html>"
        )
    )

    if end_position != -1:

        text = text[
            :end_position
            + len("</html>")
        ]

    text = text.strip()

    if len(text) < 100:

        raise ValueError(
            "Generated HTML is suspiciously short."
        )

    return text



def generate_html(
    model_name,
    description
):

    prompt = build_prompt(
        description
    )

    response = client.chat(

        model=model_name,

        messages=[

            {
                "role": "system",

                "content":
                    "You are an expert frontend web developer and UI designer. "
                    "Generate complete, visually designed, self-contained, "
                    "single-page webpages with embedded CSS and JavaScript. "
                    "Return only raw executable HTML source code."
            },

            {
                "role": "user",

                "content":
                    prompt
            }

        ],

        options={

            "temperature":
                TEMPERATURE,

            "top_p":
                TOP_P,

            "num_predict":
                NUM_PREDICT
        }
    )

    try:

        content = (
            response.message.content
        )

    except AttributeError:

        content = (
            response[
                "message"
            ][
                "content"
            ]
        )


    return clean_html(
        content
    )



def model_folder_name(
    model_name
):

    return (
        model_name
        .replace(
            ":",
            "_"
        )
        .replace(
            "/",
            "_"
        )
    )



def render_and_screenshot(
    browser,
    html_content,
    screenshot_path
):


    context = browser.new_context(

        viewport={
            "width":
                VIEWPORT_WIDTH,

            "height":
                VIEWPORT_HEIGHT
        },

        device_scale_factor=1
    )

    page = (
        context.new_page()
    )

    try:



        page.set_content(

            html_content,

            wait_until=
                "domcontentloaded",

            timeout=
                PAGE_TIMEOUT
        )



        try:

            page.wait_for_load_state(

                "load",

                timeout=10000
            )

        except Exception:

            pass


        try:

            page.evaluate(
                """
                async () => {
                    if (document.fonts) {
                        await document.fonts.ready;
                    }
                }
                """
            )

        except Exception:

            pass



        page.wait_for_timeout(
            LOAD_DELAY
        )


        page.screenshot(

            path=str(
                screenshot_path
            ),

            full_page=True
        )

    finally:

        context.close()



def main():

    print()
    print("=" * 80)
    print("ALL SLM GUI SCREENSHOT GENERATOR")
    print("=" * 80)

    print()
    print(
        f"Number of models: "
        f"{len(MODELS)}"
    )

    print(
        f"Input folder:"
    )

    print(
        f"  {REQUIREMENT_DIR}"
    )

    print(
        f"Output folder:"
    )

    print(
        f"  {SCREENSHOT_ROOT}"
    )

    print()

    check_ollama()

    check_models()


    requirements = (
        load_requirements()
    )

    SCREENSHOT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    total_requirements = (
        len(requirements)
    )

    total_jobs = (
        len(MODELS)
        *
        total_requirements
    )

    print()
    print("=" * 80)
    print("EXPERIMENT CONFIGURATION")
    print("=" * 80)

    print(
        f"Models: "
        f"{len(MODELS)}"
    )

    print(
        f"Requirements: "
        f"{total_requirements}"
    )

    print(
        f"Total generations: "
        f"{total_jobs}"
    )

    print(
        f"Viewport: "
        f"{VIEWPORT_WIDTH} x "
        f"{VIEWPORT_HEIGHT}"
    )

    print(
        f"Temperature: "
        f"{TEMPERATURE}"
    )

    print(
        f"Top-p: "
        f"{TOP_P}"
    )

    print(
        f"Max output tokens: "
        f"{NUM_PREDICT}"
    )


    with sync_playwright() as p:

        browser = (
            p.chromium.launch(
                headless=True
            )
        )

        print()
        print("✓ Chromium started")

        overall_success = 0

        overall_failed = 0

        job_number = 0


        for model_index, model_name in enumerate(
            MODELS,
            start=1
        ):

            print()
            print("#" * 80)

            print(
                f"MODEL "
                f"[{model_index}/{len(MODELS)}]"
            )

            print(
                model_name
            )

            print("#" * 80)


            model_dir = (

                SCREENSHOT_ROOT
                /
                model_folder_name(
                    model_name
                )
            )

            model_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            model_success = 0

            model_failed = 0



            for requirement_index, item in enumerate(
                requirements,
                start=1
            ):

                job_number += 1

                gui_id = (
                    item["id"]
                )

                filename = (
                    item["filename"]
                )

                description = (
                    item["description"]
                )

                screenshot_path = (

                    model_dir
                    /
                    f"{gui_id}.png"
                )

                print()
                print("=" * 80)

                print(
                    f"Job "
                    f"[{job_number}/{total_jobs}]"
                )

                print(
                    f"Model: "
                    f"{model_name}"
                )

                print(
                    f"Requirement: "
                    f"[{requirement_index}/"
                    f"{total_requirements}] "
                    f"{filename}"
                )

                print("=" * 80)

                try:

                    print(
                        "Generating GUI..."
                    )

                    start_generation = (
                        time.time()
                    )

                    html_content = (
                        generate_html(
                            model_name,
                            description
                        )
                    )

                    generation_time = (
                        time.time()
                        -
                        start_generation
                    )

                    print(
                        f"Generated in "
                        f"{generation_time:.2f}s"
                    )

                    print(
                        f"  HTML size: "
                        f"{len(html_content)} "
                        f"characters"
                    )

                    print(
                        "Rendering with Chromium..."
                    )

                    render_start = (
                        time.time()
                    )

                    render_and_screenshot(

                        browser,

                        html_content,

                        screenshot_path
                    )

                    render_time = (
                        time.time()
                        -
                        render_start
                    )

                    del html_content

                    model_success += 1

                    overall_success += 1

                    print(
                        "Screenshot saved:"
                    )

                    print(
                        f"  {screenshot_path}"
                    )

                    print(
                        f"Rendering time: "
                        f"{render_time:.2f}s"
                    )

                except Exception as e:

                    model_failed += 1

                    overall_failed += 1

                    print()
                    print(
                        "Generation failed"
                    )

                    print(
                        f"Reason: {e}"
                    )


            print()
            print("-" * 80)

            print(
                f"MODEL FINISHED: "
                f"{model_name}"
            )

            print(
                f"Successful: "
                f"{model_success}"
            )

            print(
                f"Failed: "
                f"{model_failed}"
            )

            print(
                f"Saved in:"
            )

            print(
                model_dir
            )

            print("-" * 80)

        browser.close()


    print()
    print("=" * 80)
    print("ALL MODELS FINISHED")
    print("=" * 80)

    print()

    print(
        f"Models: "
        f"{len(MODELS)}"
    )

    print(
        f"Requirements: "
        f"{total_requirements}"
    )

    print(
        f"Expected screenshots: "
        f"{total_jobs}"
    )

    print(
        f"Successful: "
        f"{overall_success}"
    )

    print(
        f"Failed: "
        f"{overall_failed}"
    )

    print()

    print(
        "Screenshot root:"
    )

    print(
        SCREENSHOT_ROOT
    )

    print()

    print(
        "HTML files saved: 0"
    )

    print()
    print("=" * 80)


if __name__ == "__main__":

    main()