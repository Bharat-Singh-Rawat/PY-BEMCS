cmake_minimum_required(VERSION 3.20)
project(PYBEMCS3D VERSION 2.0.1 LANGUAGES CXX)

# Version string shown in the app (About dialog). CI passes the release tag's
# version (e.g. -DPYBEMCS_VERSION=2.0.1); local builds use PROJECT_VERSION.
set(PYBEMCS_VERSION "${PROJECT_VERSION}" CACHE STRING "Version string shown in the app")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)

# Default to an optimised build (a plain configure would otherwise use -O0)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ── Options ──────────────────────────────────────────────────────────────────
option(USE_OPENMP    "Enable OpenMP parallelism"          ON)
option(USE_VTK       "Enable VTK 3D visualization"        ON)
option(USE_OCCT      "Enable OpenCASCADE STEP import"     ON)
option(BUILD_GUI     "Build the Qt desktop application"   ON)
option(BUILD_TESTS   "Build the physics validation tests" ON)
option(BUILD_GUI_HARNESS "Build the GUI screenshot harnesses (developer tools)" OFF)

# ── OpenMP ───────────────────────────────────────────────────────────────────
if(USE_OPENMP)
    find_package(OpenMP REQUIRED)
    # MSVC's default /openmp is OpenMP 2.0, which rejects reduction(max:...)
    # and ignores collapse; /openmp:llvm (VS 2019 16.9+) implements OpenMP 3.1.
    if(MSVC)
        set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_COMPILE_OPTIONS /openmp:llvm)
    endif()
endif()

# ── Physics core (no Qt/VTK dependency) ──────────────────────────────────────
set(CORE_SOURCES
    src/core/Grid3D.cpp
    src/core/PoissonSolver3D.cpp
    src/core/BorisPusher3D.cpp
    src/core/ParticleManager.cpp
    src/core/CollisionHandler.cpp
    src/core/SputteringModel.cpp
    src/core/ThermalSolver3D.cpp
    src/core/Simulator3D.cpp
    src/core/Materials.cpp
    src/core/SecondaryEmission.cpp
)
add_library(bemcs_core STATIC ${CORE_SOURCES})
target_include_directories(bemcs_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(bemcs_core PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
if(USE_OPENMP)
    target_link_libraries(bemcs_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# ── OpenCASCADE (STEP import) ────────────────────────────────────────────────
if(USE_OCCT)
    find_package(OpenCASCADE REQUIRED)
    # OCCT 7.8+ merged the STEP translator libraries into TKDESTEP / TKDE
    if(TARGET TKDESTEP)
        set(BEMCS_OCCT_STEP_LIBS TKDESTEP TKDE TKXSBase)
    else()
        set(BEMCS_OCCT_STEP_LIBS TKXDESTEP TKSTEP TKSTEPBase TKSTEPAttr TKSTEP209 TKXSBase)
    endif()
    set(BEMCS_OCCT_LIBS
        TKernel TKMath TKBRep TKTopAlgo TKGeomBase ${BEMCS_OCCT_STEP_LIBS}
        TKG3d TKG2d TKShHealing TKMesh TKGeomAlgo TKBO TKPrim TKBool)
endif()

# ── Geometry: CAD import and voxelisation (no Qt/VTK dependency) ─────────────
add_library(bemcs_geometry STATIC
    src/geometry/Mesh3D.cpp
    src/geometry/MeshGenerator.cpp
    src/geometry/STEPImporter.cpp
    src/geometry/Voxelizer.cpp
    src/geometry/CadDomain.cpp
)
target_link_libraries(bemcs_geometry PUBLIC bemcs_core)
set_target_properties(bemcs_geometry PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
if(USE_OCCT)
    target_compile_definitions(bemcs_geometry PUBLIC USE_OCCT)
    target_include_directories(bemcs_geometry PUBLIC ${OpenCASCADE_INCLUDE_DIR})
    target_link_libraries(bemcs_geometry PUBLIC ${BEMCS_OCCT_LIBS})
endif()

if(BUILD_TESTS)
    enable_testing()
    add_executable(bemcs_tests tests/test_physics.cpp)
    target_link_libraries(bemcs_tests PRIVATE bemcs_core bemcs_geometry)
    set_target_properties(bemcs_tests PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
    add_test(NAME physics COMMAND bemcs_tests)

    # Divergence-vs-perveance benchmark (not a ctest: takes minutes)
    add_executable(perveance_sweep benchmarks/perveance_sweep.cpp)
    target_link_libraries(perveance_sweep PRIVATE bemcs_core)
    set_target_properties(perveance_sweep PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)

    # NSTAR accel-grid pits-and-grooves erosion benchmark
    add_executable(nstar_erosion benchmarks/nstar_erosion.cpp)
    target_link_libraries(nstar_erosion PRIVATE bemcs_core)
    set_target_properties(nstar_erosion PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)

    add_executable(nstar_rehit benchmarks/nstar_rehit.cpp)
    target_link_libraries(nstar_rehit PRIVATE bemcs_core)
    set_target_properties(nstar_rehit PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)

    # CAD import example: beam extraction through a section of a STEP grid set
    add_executable(cad_beam_extraction examples/cad_beam_extraction.cpp)
    target_link_libraries(cad_beam_extraction PRIVATE bemcs_geometry)
    set_target_properties(cad_beam_extraction PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
endif()

if(NOT BUILD_GUI)
    return()
endif()

# ── Eigen (header-only) ─────────────────────────────────────────────────────
find_package(Eigen3 REQUIRED NO_MODULE)

# ── Qt6 ─────────────────────────────────────────────────────────────────────
find_package(Qt6 REQUIRED COMPONENTS Widgets OpenGLWidgets)

# ── VTK ─────────────────────────────────────────────────────────────────────
if(USE_VTK)
    find_package(VTK REQUIRED COMPONENTS
        CommonCore CommonDataModel CommonMath
        FiltersCore FiltersSources FiltersGeneral FiltersGeometry
        ImagingGeneral
        RenderingCore RenderingOpenGL2 RenderingAnnotation
        InteractionStyle InteractionWidgets
        GUISupportQt
        IOGeometry IOLegacy IOXML
    )
    add_definitions(-DUSE_VTK)
endif()

if(USE_OCCT)
    add_definitions(-DUSE_OCCT)
endif()

# ── Source files ─────────────────────────────────────────────────────────────

set(GUI_SOURCES
    src/gui/MainWindow.cpp
    src/gui/SimulationThread.cpp
    src/gui/AboutDialog.cpp
    src/gui/SimulationView3D.cpp
    src/gui/ControlPanel.cpp
    src/gui/MeshingDialog.cpp
    src/gui/GeometryImportDialog.cpp
    src/gui/ErosionMapWidget.cpp
    src/gui/Theme.cpp
)

add_executable(${PROJECT_NAME}
    src/main.cpp
    ${GUI_SOURCES}
    resources/pybemcs.qrc
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)
target_compile_definitions(${PROJECT_NAME} PRIVATE
    PYBEMCS_VERSION="${PYBEMCS_VERSION}")

# ── Link libraries ──────────────────────────────────────────────────────────
target_link_libraries(${PROJECT_NAME} PRIVATE
    bemcs_core
    bemcs_geometry
    Eigen3::Eigen
    Qt6::Widgets
    Qt6::OpenGLWidgets
)

if(USE_OPENMP)
    target_link_libraries(${PROJECT_NAME} PRIVATE OpenMP::OpenMP_CXX)
endif()

if(USE_VTK)
    target_link_libraries(${PROJECT_NAME} PRIVATE ${VTK_LIBRARIES})
    vtk_module_autoinit(TARGETS ${PROJECT_NAME} MODULES ${VTK_LIBRARIES})
endif()

if(USE_OCCT)
    target_include_directories(${PROJECT_NAME} PRIVATE ${OpenCASCADE_INCLUDE_DIR})
    target_link_libraries(${PROJECT_NAME} PRIVATE ${BEMCS_OCCT_LIBS})
endif()

# ── GUI harnesses (developer tools, off by default): drive the real
# MainWindow and save views to PNG. tests/gui_harness.cpp captures the main
# 3D view (particles); tests/gui_heatmap_harness.cpp the sputter/thermal docks.
if(BUILD_GUI_HARNESS AND USE_VTK)
  foreach(_h bemcs_gui_harness:gui_harness gui_heatmap_harness:gui_heatmap_harness)
    string(REPLACE ":" ";" _hp "${_h}")
    list(GET _hp 0 _tgt)
    list(GET _hp 1 _src)
    add_executable(${_tgt} tests/${_src}.cpp ${GUI_SOURCES} resources/pybemcs.qrc)
    target_include_directories(${_tgt} PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_compile_definitions(${_tgt} PRIVATE PYBEMCS_VERSION="${PYBEMCS_VERSION}")
    target_link_libraries(${_tgt} PRIVATE bemcs_core bemcs_geometry Eigen3::Eigen
        Qt6::Widgets Qt6::OpenGLWidgets ${VTK_LIBRARIES})
    if(USE_OPENMP)
        target_link_libraries(${_tgt} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(USE_OCCT)
        target_include_directories(${_tgt} PRIVATE ${OpenCASCADE_INCLUDE_DIR})
        target_link_libraries(${_tgt} PRIVATE ${BEMCS_OCCT_LIBS})
    endif()
    vtk_module_autoinit(TARGETS ${_tgt} MODULES ${VTK_LIBRARIES})
  endforeach()
endif()

# ── Install ──────────────────────────────────────────────────────────────────
# Windows: also copy the DLLs the application needs from the dependency
# prefix (e.g. a conda env's Library/bin) next to the executable, so the
# install tree can be packaged as-is (packaging/windows/pybemcs3d.iss).
if(WIN32 AND NOT CMAKE_VERSION VERSION_LESS 3.21)
    install(TARGETS ${PROJECT_NAME} RUNTIME_DEPENDENCY_SET bemcs_deps RUNTIME DESTINATION bin)
    set(_dep_dirs)
    foreach(_p IN LISTS CMAKE_PREFIX_PATH)
        list(APPEND _dep_dirs "${_p}/Library/bin" "${_p}/bin")
    endforeach()
    install(RUNTIME_DEPENDENCY_SET bemcs_deps DESTINATION bin
        DIRECTORIES ${_dep_dirs}
        PRE_EXCLUDE_REGEXES "api-ms-.*" "ext-ms-.*"
        POST_EXCLUDE_REGEXES ".*[Ss]ystem32/.*\\.dll")
else()
    install(TARGETS ${PROJECT_NAME} RUNTIME DESTINATION bin)
endif()
