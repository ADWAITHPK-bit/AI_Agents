import os
import socket
from io import BytesIO
from unittest.mock import patch

import pytest
import pandas as pd
import pymupdf
from urllib3.response import HTTPResponse
# Import all the tools
from tools import get_tools
from tools.web_search import web_search
from tools.webpage_reader import webpage_reader
from tools.wikipedia_search import wikipedia_search
from tools.calculator import calculator
from tools.python_executor import python_executor
from tools.pdf_reader import pdf_reader
from tools.spreadsheet_reader import spreadsheet_reader
from tools.image_analyzer import image_analyzer
from tools.audio_transcriber import audio_transcriber

def test_tool_registry():
    # Retrieve all registered tools
    tools = get_tools()
    # Check the total number of tools
    assert len(tools) == 10
    # Check whether each tool has a description
    for tool in tools:
        assert tool.description

def test_calculator():
    result = calculator.invoke({
        "expression": "10+20*3"
    })
    assert "Exact result: 70" in result

def test_calculator_invalid_input():

    result = calculator.invoke({
        "expression": "10+@"
    })

    assert "Invalid mathematical expression" in result

def test_python_executor():

    result = python_executor.invoke({
        "code": "print(sum([10, 20, 30]))"
    })

    assert result.strip() == "60"

def test_python_executor_blocked_import():
    result = python_executor.invoke({
        "code": "import os"
    })
    assert "Unsupported Python operation" in result

def test_pdf_reader():
    os.makedirs("downloads", exist_ok=True)
    file_path = "downloads/test_document.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text(
        (50, 50),
        "Artificial intelligence is a field of computer science."
    )
    document.save(file_path)
    document.close()
    try:
        # Execute the PDF reader
        result = pdf_reader.invoke({
            "file_path": file_path
        })

        # Check the extracted text
        assert "Artificial intelligence" in result
    finally:
        # Remove the temporary PDF
        os.remove(file_path)

def test_spreadsheet_reader():
    os.makedirs("downloads", exist_ok=True)
    file_path = "downloads/test_spreadsheet.xlsx"
    # Create sample tabular data
    data = {
        "Product": ["Laptop", "Mouse"],
        "Price": [50000, 500]
    }
    df = pd.DataFrame(data)
    # Save the DataFrame as an Excel file
    df.to_excel(file_path, index=False)
    try:
        result = spreadsheet_reader.invoke({
            "file_path": file_path
        })

        assert "Laptop" in result
        assert "50000" in result
        assert "Rows: 2" in result

    finally:
        # Remove the temporary spreadsheet
        os.remove(file_path)


@pytest.mark.parametrize(
    ("file_tool", "filename", "extra_args"),
    [
        (pdf_reader, "example.pdf", {}),
        (spreadsheet_reader, "example.csv", {}),
        (image_analyzer, "example.png", {"question": "Describe the image."}),
        (audio_transcriber, "example.mp3", {}),
    ],
)
def test_file_tools_reject_files_outside_downloads(tmp_path, file_tool, filename, extra_args):
    attachment = tmp_path / filename
    attachment.write_bytes(b"sample")

    result = file_tool.invoke({"file_path": str(attachment), **extra_args})

    assert "Access outside downloads directory is prohibited" in result


def test_wikipedia_search_without_results():
    with patch("tools.wikipedia_search.requests.get") as request:
        request.return_value.json.return_value = {"batchcomplete": ""}

        result = wikipedia_search.invoke({"query": "No matching article"})

    assert result == "No Wikipedia results found."


def test_webpage_reader_uses_checked_address():
    response = HTTPResponse(
        body=BytesIO(b"<html><body><header>Menu</header><p>Example Domain</p></body></html>"),
        status=200,
        preload_content=False,
    )
    with (
        patch("tools.webpage_reader.socket.getaddrinfo") as resolve,
        patch("tools.webpage_reader.HTTPSConnectionPool") as create_pool,
    ):
        resolve.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.215.14", 443))]
        create_pool.return_value.urlopen.return_value = response

        result = webpage_reader.invoke({"url": "https://example.com/article"})

    assert result == "Example Domain"
    assert create_pool.call_args.args == ("93.184.215.14",)
    assert create_pool.call_args.kwargs["assert_hostname"] == "example.com"
    assert create_pool.return_value.urlopen.call_args.kwargs["headers"]["Host"] == "example.com"


def test_webpage_reader_rechecks_redirect_destination():
    response = HTTPResponse(status=302, headers={"Location": "https://local.example/"})
    with (
        patch("tools.webpage_reader.socket.getaddrinfo") as resolve,
        patch("tools.webpage_reader.HTTPSConnectionPool") as create_pool,
    ):
        resolve.side_effect = [
            [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.215.14", 443))],
            [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 443))],
        ]
        create_pool.return_value.urlopen.return_value = response

        result = webpage_reader.invoke({"url": "https://example.com/"})

    assert "Webpage destinations must resolve to public addresses" in result
    create_pool.assert_called_once()


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Live internet tests disabled"
)
def test_web_search():
    result = web_search.invoke({
        "query": "LangGraph Python framework"
    })

    assert isinstance(result, str)
    assert "Title:" in result
    assert "URL:" in result
    assert "Web search failed" not in result

@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Live internet tests disabled"
)
def test_webpage_reader():
    result = webpage_reader.invoke({
        "url": "https://example.com"
    })
    assert "Example Domain" in result

@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Live internet tests disabled"
)
def test_wikipedia_search():
    result = wikipedia_search.invoke({
        "query": "Artificial intelligence"
    })
    assert isinstance(result, str)
    assert "Title:" in result
    assert "Content:" in result
    assert "Wikipedia search failed" not in result

def test_image_analyzer_missing_file():
    result = image_analyzer.invoke({
        "file_path": "downloads/nonexistent.png",
        "question": "Describe this image."
    })
    assert "not found" in result.lower()

def test_audio_transcriber_missing_file():
    result = audio_transcriber.invoke({
        "file_path": "downloads/nonexistent.mp3"
    })
    assert "not found" in result.lower()
