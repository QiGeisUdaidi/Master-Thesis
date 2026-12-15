from pathlib import Path
import os
import re
import time

from openai import OpenAI
from playwright.sync_api import sync_playwright


MODEL_NAME = "gpt-5.6"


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



SCREENSHOT_DIR = (
    SCREENSHOT_ROOT
    / "gpt-5.6"
)



TEMPERATURE = 0.2

TOP_P = 0.9

NUM_PREDICT = 8192



VIEWPORT_WIDTH = 1440

VIEWPORT_HEIGHT = 900

LOAD_DELAY = 3000

PAGE_TIMEOUT = 60000


client = OpenAI()



def check_openai():

    print("=" * 80)
    print("Checking OpenAI configuration...")
    print("=" * 80)

    api_key = os.getenv(
        "OPENAI_API_KEY"
    )


def load_requirements():

    print()
    print("=" * 80)
    print("Loading requirements ...")
    print("=" * 80)

    print()
    print("Requirement directory:")
    print(REQUIREMENT_DIR)
    print()

    if not REQUIREMENT_DIR.exists():
        raise FileNotFoundError(
            f"""
Requirement folder does not exist:

{REQUIREMENT_DIR}
"""
        )

    target_ids = [str(i) for i in range(1, 51)]
    requirements = []
    missing_files = []

    for gui_id in target_ids:

        file_path = REQUIREMENT_DIR / f"{gui_id}.txt"

        if not file_path.exists():
            missing_files.append(str(file_path))
            continue

        try:

            description = (
                file_path.read_text(
                    encoding="utf-8-sig"
                ).strip()
            )

        except UnicodeDecodeError:

            print(
                f" Cannot read: "
                f"{file_path.name}"
            )

            continue

        if not description:

            print(
                f" Empty file skipped: "
                f"{file_path.name}"
            )

            continue

        requirements.append(
            {
                "id": gui_id,
                "filename": file_path.name,
                "description": description
            }
        )

    if missing_files:
        raise FileNotFoundError(
            "The following required files are missing:\n"
            + "\n".join(f"  - {name}" for name in missing_files)
        )

    if len(requirements) != len(target_ids):
         raise RuntimeError(
             f"Expected {len(target_ids)} valid requirements, but loaded {len(requirements)}."
    )

    print(
        f" Loaded {len(requirements)} requirements"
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


{description}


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
    description
):

    prompt = build_prompt(
        description
    )


    response = client.responses.create(

        model=MODEL_NAME,

        instructions=(
            "You are an expert frontend web developer. "
            "Generate complete runnable webpages. "
            "Return only raw HTML source code."
        ),

        input=prompt,

        max_output_tokens=NUM_PREDICT,

        reasoning={
            "effort": "none"
        },

        temperature=TEMPERATURE,

        top_p=TOP_P
    )


    content = (
        response.output_text
    )



    return clean_html(
        content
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
    print("GPT GUI SCREENSHOT GENERATOR - REQUIREMENTS 10-14")
    print("=" * 80)

    print()

    print(
        f"Model:"
    )

    print(
        f"  {MODEL_NAME}"
    )

    print()

    print(
        "Input folder:"
    )

    print(
        f"  {REQUIREMENT_DIR}"
    )

    print()

    print(
        "Output folder:"
    )

    print(
        f"  {SCREENSHOT_DIR}"
    )

    print()

    print(
        f"Viewport: "
        f"{VIEWPORT_WIDTH} x "
        f"{VIEWPORT_HEIGHT}"
    )

    print()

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

    print()


    check_openai()



    requirements = (
        load_requirements()
    )


    SCREENSHOT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    total = (
        len(requirements)
    )

    success = 0

    failed = 0

    print()
    print("=" * 80)
    print("Starting Chromium...")
    print("=" * 80)

    with sync_playwright() as p:

        browser = (
            p.chromium.launch(
                headless=True
            )
        )

        print()
        print(
            " Chromium started"
        )


        for index, item in enumerate(
            requirements,
            start=1
        ):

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
                SCREENSHOT_DIR
                / f"{gui_id}.png"
            )

            print()
            print("=" * 80)

            print(
                f"[{index}/{total}] "
                f"{filename}"
            )

            print("=" * 80)

            try:


                print(
                    f" Generating GUI with "
                    f"{MODEL_NAME}..."
                )

                generation_start = (
                    time.time()
                )

                html_content = (
                    generate_html(
                        description
                    )
                )

                generation_time = (
                    time.time()
                    -
                    generation_start
                )

                print(
                    f" Generation completed "
                    f"in {generation_time:.2f}s"
                )

                print(
                    f"  Generated HTML size: "
                    f"{len(html_content)} "
                    f"characters"
                )


                print(
                    " Rendering webpage "
                    "with Chromium..."
                )

                render_start = (
                    time.time()
                )

                render_and_screenshot(

                    browser=
                        browser,

                    html_content=
                        html_content,

                    screenshot_path=
                        screenshot_path
                )

                render_time = (
                    time.time()
                    -
                    render_start
                )


                del html_content

                success += 1

                print(
                    " Screenshot generated"
                )

                print(
                    " Saved to:"
                )

                print(
                    f"  {screenshot_path}"
                )

                print(
                    f" Rendering time: "
                    f"{render_time:.2f}s"
                )

            except Exception as e:

                failed += 1

                print()

                print(
                    " GUI generation failed"
                )

                print(
                    f"Reason: {e}"
                )


            print()

        browser.close()


    print()
    print("=" * 80)
    print("GPT GENERATION FINISHED")
    print("=" * 80)

    print()

    print(
        f"Model:"
    )

    print(
        f"  {MODEL_NAME}"
    )

    print()

    print(
        f"Total requirements: "
        f"{total}"
    )

    print(
        f"Successful: "
        f"{success}"
    )

    print(
        f"Failed: "
        f"{failed}"
    )

    print()

    print(
        "Screenshots saved in:"
    )

    print(
        SCREENSHOT_DIR
    )

    print()

    print(
        "HTML files saved: 0"
    )

    print()

    print("=" * 80)


if __name__ == "__main__":

    main()