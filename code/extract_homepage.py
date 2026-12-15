from pathlib import Path
from openai import OpenAI
import time


MODEL = "gpt-5.6-luna"

INPUT_DIR = Path.home() / "Desktop" / "raw_requirements"
OUTPUT_DIR = Path.home() / "Desktop" / "homepage_requirements"

client = OpenAI()


INSTRUCTIONS = """
You are preparing website requirements for a single-page GUI generation benchmark.

Your task is to transform the provided original multi-page website
description into ONE Homepage requirement.

Follow these rules strictly:

1. Keep ONLY the Homepage.

2. Do not create separate requirements for any other pages.

3. Remove all cross-page interaction descriptions, including:
   - if I click
   - clicking
   - takes me to
   - navigate to
   - leads to
   - access another page
   - return to the homepage
   - jump between pages

4. Do not describe what happens after clicking a navigation item,
   button, card, logo, link, or menu item.

5. Do not describe:
   - page transitions
   - hyperlink behavior
   - dropdown behavior
   - pagination behavior
   - navigation logic
   - form submission behavior

6. Navigation menu labels and buttons can still be visually present
   on the Homepage.

7. Extract useful UI content from the original description that can
   reasonably be presented as an overview on the Homepage.

8. Do not invent unsupported products, sections, facts, statistics,
   brands, or content.

9. Preserve important names and labels from the original description.

10. The requirement will be used ONLY to generate the visual UI of
    one webpage.

11. Write in English.

12. Output ONLY the transformed requirement.
    Do not explain your reasoning.

Use approximately this format:

I want to build a [name] website.

When someone opens the site, they arrive at the Homepage, which serves
as the main entry point for ...

The Homepage has a main navigation menu at the top with ...

The Homepage should introduce ...

The Homepage should clearly present:

• ...

• ...

• ...

The Homepage serves as the central overview of ... and presents ...
within a single-page interface.
"""


def extract_homepage(original_text):

    response = client.responses.create(
        model=MODEL,
        instructions=INSTRUCTIONS,
        input=f"""
Here is the original website requirement:

{original_text}

Transform it into a single Homepage UI requirement.
""",
    )

    return response.output_text.strip()



def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.glob("*.txt"))

    if len(files) == 0:
        print(f"No .txt files found in:")
        print(INPUT_DIR)
        return

    print("=" * 70)
    print("GPT Homepage Requirement Extractor")
    print("=" * 70)

    print(f"Model: {MODEL}")
    print(f"Input folder:  {INPUT_DIR}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Total files: {len(files)}")

    for i, input_file in enumerate(files, 1):

        output_file = OUTPUT_DIR / input_file.name

        print("\n" + "-" * 70)
        print(f"[{i}/{len(files)}] {input_file.name}")

        if output_file.exists():
            print("Already exists -> skipped")
            continue

        try:

            original_text = input_file.read_text(
                encoding="utf-8"
            ).strip()

            if not original_text:
                print("Empty file -> skipped")
                continue

            print("Processing with GPT...")

            result = extract_homepage(original_text)

            output_file.write_text(
                result,
                encoding="utf-8"
            )

            print("Done")
            print(f"Saved: {output_file}")

        except Exception as e:

            print("ERROR:")
            print(e)

        time.sleep(0.5)

    print("\n" + "=" * 70)
    print("ALL DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()