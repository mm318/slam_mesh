/*
 * Minimal static plugin registration for Habitat scene/image/font loading.
 * These match the plugins linked into the upstream Habitat-Sim viewer target.
 */

#include "MagnumPlugins/AnyImageConverter/configure.h"
#include "MagnumPlugins/AnyImageImporter/configure.h"
#include "MagnumPlugins/AnySceneImporter/configure.h"
#include "MagnumPlugins/BasisImporter/configure.h"
#include "MagnumPlugins/GltfImporter/configure.h"
#include "MagnumPlugins/KtxImporter/configure.h"
#include "MagnumPlugins/PrimitiveImporter/configure.h"
#include "MagnumPlugins/StanfordImporter/configure.h"
#include "MagnumPlugins/StbImageConverter/configure.h"
#include "MagnumPlugins/StbImageImporter/configure.h"
#include "MagnumPlugins/StbTrueTypeFont/configure.h"
#include "MagnumPlugins/UfbxImporter/configure.h"

#include <Corrade/PluginManager/AbstractManager.h>
#include <Corrade/Utility/Macros.h>

#ifdef MAGNUM_ANYIMAGECONVERTER_BUILD_STATIC
int importAnyImageConverter() {
  CORRADE_PLUGIN_IMPORT(AnyImageConverter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importAnyImageConverter)
#endif

#ifdef MAGNUM_ANYIMAGEIMPORTER_BUILD_STATIC
int importAnyImageImporter() {
  CORRADE_PLUGIN_IMPORT(AnyImageImporter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importAnyImageImporter)
#endif

#ifdef MAGNUM_ANYSCENEIMPORTER_BUILD_STATIC
int importAnySceneImporter() {
  CORRADE_PLUGIN_IMPORT(AnySceneImporter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importAnySceneImporter)
#endif

#ifdef MAGNUM_BASISIMPORTER_BUILD_STATIC
int importBasisImporter() {
  CORRADE_PLUGIN_IMPORT(BasisImporter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importBasisImporter)
#endif

#ifdef MAGNUM_GLTFIMPORTER_BUILD_STATIC
int importGltfImporter() {
  CORRADE_PLUGIN_IMPORT(GltfImporter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importGltfImporter)
#endif

#ifdef MAGNUM_KTXIMPORTER_BUILD_STATIC
int importKtxImporter() {
  CORRADE_PLUGIN_IMPORT(KtxImporter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importKtxImporter)
#endif

#ifdef MAGNUM_PRIMITIVEIMPORTER_BUILD_STATIC
int importPrimitiveImporter() {
  CORRADE_PLUGIN_IMPORT(PrimitiveImporter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importPrimitiveImporter)
#endif

#ifdef MAGNUM_STANFORDIMPORTER_BUILD_STATIC
int importStanfordImporter() {
  CORRADE_PLUGIN_IMPORT(StanfordImporter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importStanfordImporter)
#endif

#ifdef MAGNUM_STBIMAGECONVERTER_BUILD_STATIC
int importStbImageConverter() {
  CORRADE_PLUGIN_IMPORT(StbImageConverter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importStbImageConverter)
#endif

#ifdef MAGNUM_STBIMAGEIMPORTER_BUILD_STATIC
int importStbImageImporter() {
  CORRADE_PLUGIN_IMPORT(StbImageImporter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importStbImageImporter)
#endif

#ifdef MAGNUM_STBTRUETYPEFONT_BUILD_STATIC
int importStbTrueTypeFont() {
  CORRADE_PLUGIN_IMPORT(StbTrueTypeFont)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importStbTrueTypeFont)
#endif

#ifdef MAGNUM_UFBXIMPORTER_BUILD_STATIC
int importUfbxImporter() {
  CORRADE_PLUGIN_IMPORT(UfbxImporter)
  return 1;
}
CORRADE_AUTOMATIC_INITIALIZER(importUfbxImporter)
#endif
