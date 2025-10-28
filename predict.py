from cog import BasePredictor, Input
import requests
from typing import Iterator


class Predictor(BasePredictor):
    def predict(
        self,
        message: str = Input(description="Input message to send to LangFlow"),
        session_id: str = Input(
            description="Session ID for maintaining conversation context (optional)",
            default=""
        )
    ) -> str:
        """
        Send message to LangFlow API and return the AI response.
        This model acts as a proxy frontend to call the external LangFlow workflow.
        """
        # LangFlow API endpoint (from the provided cURL command)
        LANGFLOW_API_URL = "https://disreputable-haunting-57pw4744gv529v4-7861.app.github.dev/api/v1/run/80693ef8-b45b-49d0-a6a3-0bfb51d5e5cf?stream=false"

        # Prepare the payload matching the cURL command data
        payload = {
            "output_type": "chat",
            "input_type": "chat",
            "input_value": message,
            "session_id": session_id if session_id else "default_session"
        }

        # Make the POST request to LangFlow
        try:
            response = requests.post(
                LANGFLOW_API_URL,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=60  # 60 second timeout for LangFlow processing
            )

            # Check if request was successful
            if response.status_code != 200:
                raise Exception(
                    f"LangFlow API request failed with status code {response.status_code}. "
                    f"Response: {response.text}"
                )

            # Parse the JSON response
            response_data = response.json()

            # Extract the AI reply from LangFlow response structure
            # LangFlow typically returns nested structure like:
            # {outputs: [{outputs: [{results: {message: {text: "..."}}}]}]}
            try:
                # Navigate through the nested structure to find the text response
                outputs = response_data.get("outputs", [])
                if outputs and len(outputs) > 0:
                    nested_outputs = outputs[0].get("outputs", [])
                    if nested_outputs and len(nested_outputs) > 0:
                        results = nested_outputs[0].get("results", {})
                        message_data = results.get("message", {})
                        text = message_data.get("text", "")

                        if text:
                            return text

                # Alternative structure: Try direct message access
                if "message" in response_data:
                    text = response_data.get("message", {}).get("text", "")
                    if text:
                        return text

                # If no text found in expected locations, return formatted response
                raise Exception(
                    f"Could not extract text from LangFlow response. "
                    f"Response structure: {response_data}"
                )

            except (KeyError, IndexError, AttributeError, TypeError) as e:
                # If parsing fails, raise error with full response for debugging
                raise Exception(
                    f"Failed to parse LangFlow response structure: {str(e)}. "
                    f"Full response: {response_data}"
                )

        except requests.exceptions.Timeout:
            raise Exception(
                "Request to LangFlow API timed out after 60 seconds. "
                "The workflow may be taking too long to process."
            )
        except requests.exceptions.ConnectionError as e:
            raise Exception(
                f"Failed to connect to LangFlow API. "
                f"Please check if the endpoint is accessible: {str(e)}"
            )
        except requests.exceptions.RequestException as e:
            raise Exception(
                f"An error occurred while calling LangFlow API: {str(e)}"
            )
