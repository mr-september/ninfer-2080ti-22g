ninfer_add_test(ninfer_inkling2_tokenizer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading ninfer::json)
set_tests_properties(ninfer_inkling2_tokenizer_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_inkling2_chat_template_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_chat_template.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime ninfer_core ninfer::json)
set_tests_properties(ninfer_inkling2_chat_template_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_inkling2_output_session_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_output_session.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core ninfer::json)

ninfer_add_test(ninfer_inkling2_frontend_artifact_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_artifact.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime ninfer_core ninfer::json)
set_tests_properties(ninfer_inkling2_frontend_artifact_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_inkling2_sequence_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sequence_plan.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)

ninfer_add_test(ninfer_inkling2_residual_edit_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_residual_edit.cpp"
  LIBRARIES ninfer_model_loading ninfer_core)

ninfer_add_test(ninfer_inkling2_image_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)
