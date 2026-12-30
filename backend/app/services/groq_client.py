import json
import os
import time

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, APIError


# E:\Quant_Nexa\.env
ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
load_dotenv(ENV_PATH)


@lru_cache(maxsize=1)
def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found in .env")

    return Groq(
        api_key=api_key,
        timeout=120,
        max_retries=2,
    )


def get_model():
    return os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b",
    )


def ask_groq_json(system_prompt, user_prompt, max_tokens=6000):
    client = get_groq_client()

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=get_model(),
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                response_format={"type": "json_object"},
                temperature=0,
                max_completion_tokens=max_tokens,
            )

            content = response.choices[0].message.content

            if not content:
                raise ValueError("Empty Groq response")

            return json.loads(content)

        except APIError as exc:
            status_code = getattr(exc, "status_code", None)

            if status_code in (400, 401, 403, 404):
                raise RuntimeError(
                    f"Groq request failed. Status: {status_code}"
                ) from exc

            if attempt == 2:
                raise RuntimeError(
                    f"Groq request failed after retries. Status: {status_code}"
                ) from exc

        except (ValueError, json.JSONDecodeError) as exc:
            if attempt == 2:
                raise RuntimeError(
                    "Groq did not return valid JSON"
                ) from exc

        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Groq request failed: {type(exc).__name__}: {exc}"
                ) from exc

        time.sleep(2 ** (attempt + 1))

    raise RuntimeError("Unable to get Groq response")