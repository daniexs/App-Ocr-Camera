import { useCallback, useRef, useState } from 'react';
import { ActivityIndicator, Alert, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { router, useFocusEffect } from 'expo-router';
import { CameraView, useCameraPermissions } from 'expo-camera';
import { SafeAreaView } from 'react-native-safe-area-context';
import { StatusBar } from 'expo-status-bar';
import { useFlow } from '../src/FlowContext';

export default function CameraPage() {
  const cameraRef = useRef(null);
  const [permission, requestPermission] = useCameraPermissions();
  const [takingPhoto, setTakingPhoto] = useState(false);
  const [focused, setFocused] = useState(true);
  const { documentType, capture, busy } = useFlow();

  useFocusEffect(useCallback(() => {
    setFocused(true);
    return () => setFocused(false);
  }, []));

  const takePhoto = async () => {
    if (!permission?.granted) {
      const result = await requestPermission();
      if (!result.granted) return;
    }
    if (!cameraRef.current || takingPhoto) return;
    setTakingPhoto(true);
    try {
      const image = await cameraRef.current.takePictureAsync({ quality: 1, skipProcessing: false });
      router.push('/review');
      await capture(image.uri);
    } catch (error) {
      Alert.alert('Tidak dapat mengambil foto', error.message || 'Coba lagi.');
    } finally {
      setTakingPhoto(false);
    }
  };

  if (permission && !permission.granted) {
    return <SafeAreaView style={s.permission}><StatusBar style="light" /><Text style={s.hint}>Izinkan akses kamera untuk memindai {documentType}.</Text><TouchableOpacity onPress={requestPermission} style={s.permissionButton}><Text style={s.permissionButtonText}>Izinkan kamera</Text></TouchableOpacity></SafeAreaView>;
  }

  return (
    <SafeAreaView style={s.safe} edges={['left', 'right', 'bottom']}>
      <StatusBar style="light" />
      <View style={s.content}>
        <Text style={s.title}>Foto {documentType}</Text><Text style={s.hint}>Penuhi bingkai dengan dokumen. Jaga kamera sejajar, fokus, dan hindari pantulan cahaya.</Text>
        <View style={s.cameraWrap}>{focused && <CameraView ref={cameraRef} style={StyleSheet.absoluteFill} facing="back" responsiveOrientationWhenOrientationLocked={false} />}<View pointerEvents="none" style={s.frame}><View style={s.cornerTL} /><View style={s.cornerTR} /><View style={s.cornerBL} /><View style={s.cornerBR} /></View></View>
        <TouchableOpacity style={s.shutterOuter} onPress={takePhoto} disabled={takingPhoto || busy}>{takingPhoto || busy ? <ActivityIndicator color="#137C68" /> : <View style={s.shutterInner} />}</TouchableOpacity>
      </View>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({ safe: { flex: 1, backgroundColor: '#101A17' }, content: { flex: 1, paddingHorizontal: 20, paddingBottom: 20, alignItems: 'center' }, title: { color: '#fff', fontWeight: '700', fontSize: 18, marginTop: 18 }, hint: { color: '#AAB9B4', textAlign: 'center', fontSize: 12, lineHeight: 19, marginTop: 9, marginHorizontal: 12 }, cameraWrap: { flex: 1, width: '100%', maxHeight: 480, borderRadius: 20, overflow: 'hidden', marginTop: 24 }, frame: { position: 'absolute', left: 18, right: 18, top: '28%', height: '43%' }, cornerTL: { position: 'absolute', left: 0, top: 0, width: 28, height: 28, borderLeftWidth: 3, borderTopWidth: 3, borderColor: '#C5EDDD', borderTopLeftRadius: 9 }, cornerTR: { position: 'absolute', right: 0, top: 0, width: 28, height: 28, borderRightWidth: 3, borderTopWidth: 3, borderColor: '#C5EDDD', borderTopRightRadius: 9 }, cornerBL: { position: 'absolute', left: 0, bottom: 0, width: 28, height: 28, borderLeftWidth: 3, borderBottomWidth: 3, borderColor: '#C5EDDD', borderBottomLeftRadius: 9 }, cornerBR: { position: 'absolute', right: 0, bottom: 0, width: 28, height: 28, borderRightWidth: 3, borderBottomWidth: 3, borderColor: '#C5EDDD', borderBottomRightRadius: 9 }, shutterOuter: { width: 72, height: 72, borderRadius: 40, borderWidth: 3, borderColor: '#DAE9E3', marginTop: 22, alignItems: 'center', justifyContent: 'center' }, shutterInner: { width: 54, height: 54, borderRadius: 30, backgroundColor: '#fff' }, permission: { flex: 1, backgroundColor: '#101A17', justifyContent: 'center', padding: 24 }, permissionButton: { backgroundColor: '#137C68', padding: 16, borderRadius: 12, marginTop: 20, alignItems: 'center' }, permissionButtonText: { color: '#fff', fontWeight: '700' } });
