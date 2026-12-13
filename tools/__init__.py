from .web_search import web_search
from .webpage_reader import webpage_reader
from .wikipedia_search import wikipedia_search
from .calculator import calculator
from .python_executor import python_executor
from .pdf_reader import pdf_reader
from .spreadsheet_reader import spreadsheet_reader
from .image_analyzer import image_analyzer
from .audio_transcriber import audio_transcriber
from .source_reader import source_reader

ALL_TOOLS = [
    web_search,
    webpage_reader,
    wikipedia_search,
    calculator,
    python_executor,
    pdf_reader,
    spreadsheet_reader,
    image_analyzer,
    audio_transcriber,
    source_reader
]

def get_tools():
    return ALL_TOOLS.copy()