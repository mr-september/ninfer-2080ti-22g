ninfer_add_test(ninfer_inkling2_tokenizer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading ninfer::json)
set_tests_properties(ninfer_inkling2_tokenizer_test PROPERTIES SKIP_RETURN_CODE 77)
