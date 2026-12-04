"""
Facade for voice generation: speech synthesis in any voice, cloning and designing voices,
and singing (``sing``, ``convert_singing``).

>>> import voxy
>>> {'elevenlabs', 'say', 'aix', 'fal', 'voicestudio', 'csm'} <= set(voxy.speech_model_factories)
True
"""

from voxy.base import (
    create_speech_model,
    register_speech_model,
    speech_model_factories,
    canonical_backend,
    audio_to_text,
    cleanup_audio,
    Speech,
    SpeechModel,
    VoiceInfo,
    VoiceProfile,
)
from voxy.elevenlabs_model import ElevenLabsSpeechModel
from voxy.stores import voxy_data_dir, voices_store, samples_store, sources_store
from voxy.library import (
    save_voice,
    add_character,
    load_voice,
    find_voice,
    clone_from_samples,
    design_from_description,
)
from voxy.splice import replace_words
from voxy.pauses import (
    Section,
    native_break_for,
    parse_sections,
    plan_sections,
    register_native_breaks,
)
from voxy.plan import Request, plan_requests
from voxy.language import (
    LanguageIgnoredWarning,
    LanguageOption,
    LanguageUnsetWarning,
    language_option,
    language_options,
    register_language_option,
)
from voxy.direction import (
    DIRECTIONS,
    Dialect,
    Directed,
    INLINE,
    PLAIN,
    dialect_for,
    directions,
    instruction_dialect,
    plan_directions,
    register_dialect,
    strip_directions,
)
from voxy.speech_cache import (
    SpeechCache,
    TakeRejected,
    cached_synthesizer,
    default_speech_cache_dir,
    speaking_rate_check,
)
from voxy.takes import Take, Takes, segment_key, takes_store
from voxy.facade import (
    text_to_speech,
    speech_to_speech,
    list_voices,
    voice_id,
    resolve_voice,
    get_speech_model,
    clear_speech_models,
)
from voxy.singing import (
    sing,
    convert_singing,
    close_singing_models,
    singing_voice,
    synthetic_singing_voice,
    singing_backends,
    register_singing_backend,
    SingingBackend,
)
