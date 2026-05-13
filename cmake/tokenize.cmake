# Greedy-longest-match World tokenizer (PoC, slow-but-simple).
#
# Mirrors tools/convert.py:tokenize_greedy. Hex-encodes the input via
# string(HEX ...) so we can probe vocab keys as raw byte sequences, then
# at each position tries lengths from TOK_MAX_LEN down to 1 and emits
# the first hit. Vocab must have been baked by tools/bake_tokenizer.py.
#
# Caller must have included build_real/weights/tokenizer.cmake first
# (provides TOK_MAX_LEN and the TOK_<hex> map).

function(tokenize TEXT OUT_IDS)
  if(NOT DEFINED TOK_MAX_LEN)
    message(FATAL_ERROR
      "tokenize(): TOK_MAX_LEN not set — include tokenizer.cmake first")
  endif()
  string(HEX "${TEXT}" _hex)
  string(LENGTH "${_hex}" _nh)
  set(_ids "")
  set(_p 0)
  while(_p LESS _nh)
    math(EXPR _remain_bytes "(${_nh} - ${_p}) / 2")
    set(_try ${TOK_MAX_LEN})
    if(_try GREATER ${_remain_bytes})
      set(_try ${_remain_bytes})
    endif()
    set(_found "")
    set(_match_hlen 0)
    while(_try GREATER 0)
      math(EXPR _hlen "${_try} * 2")
      string(SUBSTRING "${_hex}" ${_p} ${_hlen} _key)
      if(DEFINED TOK_${_key})
        set(_found "${TOK_${_key}}")
        set(_match_hlen ${_hlen})
        break()
      endif()
      math(EXPR _try "${_try} - 1")
    endwhile()
    if(_found STREQUAL "")
      math(EXPR _bytepos "${_p} / 2")
      string(SUBSTRING "${_hex}" ${_p} 2 _badbyte)
      message(FATAL_ERROR
        "tokenize(): no vocab match at byte ${_bytepos} (0x${_badbyte})")
    endif()
    list(APPEND _ids "${_found}")
    math(EXPR _p "${_p} + ${_match_hlen}")
  endwhile()
  set(${OUT_IDS} "${_ids}" PARENT_SCOPE)
endfunction()
