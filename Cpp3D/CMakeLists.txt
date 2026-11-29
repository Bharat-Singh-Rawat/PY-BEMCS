cmake_minimum_required(VERSION 3.20)
project(PYBEMCS3D VERSION 1.0.0 LANGUAGES CXX)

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

# ── OpenMP ───────────────────────────────────────────────────────────────────
if(USE_OPENMP)
    find_package(OpenMP REQUIRED)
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
    target_link_libraries(bemcs_geometry PUBLIC
        TKernel TKMath TKBRep TKTopAlgo TKGeomBase
        TKXDESTEP TKSTEP TKSTEPBase TKSTEPAttr TKSTEP209 TKXSBase
        TKG3d TKG2d TKShHealing
        TKMesh TKGeomAlgo TKBO TKPrim TKBool
    )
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
    target_link_libraries(${PROJECT_NAME} PRIVATE
        TKernel TKMath TKBRep TKTopAlgo TKGeomBase
        TKXDESTEP TKSTEP TKSTEPBase TKSTEPAttr TKSTEP209 TKXSBase
        TKG3d TKG2d TKShHealing
        TKMesh TKGeomAlgo
    )
endif()

# ── Install ──────────────────────────────────────────────────────────────────
install(TARGETS ${PROJECT_NAME} RUNTIME DESTINATION bin)
