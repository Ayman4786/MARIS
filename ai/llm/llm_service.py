from groq import Groq
from dotenv import load_dotenv

import os
import base64
from pathlib import Path


# --------------------------------------------------
# Load environment variables
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("❌ GROQ API KEY NOT FOUND")


# --------------------------------------------------
# Groq Client
# --------------------------------------------------

client = Groq(api_key=api_key)

MODEL_NAME = "qwen/qwen3.6-27b"


# --------------------------------------------------
# Remove Qwen thinking output
# --------------------------------------------------

def remove_thinking(text: str) -> str:

    if not text:
        return ""

    if "<think>" in text:

        if "</think>" in text:
            text = text.split("</think>", 1)[1]

        else:
            text = text.split("<think>", 1)[0]

    return text.strip()


# --------------------------------------------------
# Encode local image as Base64
# --------------------------------------------------

def encode_image(image_path: str) -> str:

    with open(image_path, "rb") as image_file:

        return base64.b64encode(
            image_file.read()
        ).decode("utf-8")


# --------------------------------------------------
# Detect image MIME type
# --------------------------------------------------

def get_image_mime_type(image_path: str) -> str:

    extension = Path(image_path).suffix.lower()

    if extension == ".png":
        return "image/png"

    if extension in [".jpg", ".jpeg"]:
        return "image/jpeg"

    if extension == ".webp":
        return "image/webp"

    return "image/png"


# --------------------------------------------------
# Generate Answer
# --------------------------------------------------

def generate_answer(prompt, image_paths=None):

    try:

        # --------------------------------------------------
        # Text content
        # --------------------------------------------------

        content = [
            {
                "type": "text",
                "text": prompt
            }
        ]


        # --------------------------------------------------
        # Add images
        # --------------------------------------------------

        if image_paths:

            print("\nIMAGES BEING SENT TO LLM:\n")

            for image_path in image_paths:

                if not image_path:
                    continue

                path = Path(image_path)

                if not path.exists():

                    print(
                        f"❌ Image does not exist: {image_path}"
                    )

                    continue


                # Encode image

                base64_image = encode_image(
                    str(path)
                )

                mime_type = get_image_mime_type(
                    str(path)
                )


                # Add image to multimodal content

                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                f"data:{mime_type};base64,"
                                f"{base64_image}"
                            )
                        }
                    }
                )

                print(
                    f"✅ Image added: {image_path}"
                )


        # --------------------------------------------------
        # Send request to Groq
        # --------------------------------------------------

        response = client.chat.completions.create(

            model=MODEL_NAME,

            messages=[
                {
                    "role": "user",
                    "content": content
                }
            ]
        )


        # --------------------------------------------------
        # Get response
        # --------------------------------------------------

        answer = response.choices[0].message.content

        answer = remove_thinking(answer)

        return answer


    # --------------------------------------------------
    # Error handling
    # --------------------------------------------------

    except Exception as e:

        error_message = str(e).lower()


        if (
            "401" in error_message
            or "authentication" in error_message
            or "api key" in error_message
            or "invalid api key" in error_message
        ):

            print("\n❌ GROQ API KEY ERROR")
            print(
                "Your Groq API key may be expired or invalid."
            )
            print(
                "Please update GROQ_API_KEY in your .env file.\n"
            )

            return (
                "LLM API key is invalid or expired. "
                "Please update the API key."
            )


        print("\n❌ GROQ API ERROR")
        print(f"Error: {e}\n")

        return (
            "The LLM service is currently unavailable."
        )