import { useCallback, useRef, useState } from 'react';
import { ActivityIndicator, Alert, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { router, useFocusEffect } from 'expo-router';
import { CameraView, useCameraPermissions } from 'expo-camera';
import { SafeAreaView } from 'react-native-safe-area-context';
import { StatusBar } from 'expo-status-bar';
import { useFlow } from '../src/FlowContext';
import { KTP_ASPECT_RATIO } from '../src/ktpCropper';
import { useKtpScanner } from '../src/useKtpScanner';

export default function CameraPage() {
  const cameraRef = useRef(null);
  const [permission, requestPermission] = useCameraPermissions();
  const [focused, setFocused] = useState(true);
  const [viewport, setViewport] = useState({ width: 0, height: 0 });
  const [frame, setFrame] = useState(null);
  const { documentType, applyScanResult, busy } = useFlow();
  const onScanResult = useCallback((result) => {
    applyScanResult(result);
    router.push('/review');
  }, [applyScanResult]);
  const { scan, scanning } = useKtpScanner(onScanResult);

  useFocusEffect(useCallback(() => {
    setFocused(true);
    return () => setFocused(false);
  }, []));

  const takePhoto = async () => {
    if (!permission?.granted) {
      const result = await requestPermission();
      if (!result.granted) return;
    }
    if (!cameraRef.current || scanning || !frame || !viewport.width || !viewport.height) return;
    try {
      await scan(async () => {
        const image = await cameraRef.current.takePictureAsync({ quality: 1, skipProcessing: false });
        return { uri: image.uri, width: image.width, height: image.height };
      }, viewport, frame, 1);
    } catch (error) {
      Alert.alert('Pemindaian gagal', error.message || 'Coba lagi dengan KTP berada di dalam bingkai.');
    }
  };

  if (permission && !permission.granted) {
    return <SafeAreaView style={s.permission}><StatusBar style="light" /><Text style={s.hint}>Izinkan akses kamera untuk memindai {documentType}.</Text><TouchableOpacity onPress={requestPermission} style={s.permissionButton}><Text style={s.permissionButtonText}>Izinkan kamera</Text></TouchableOpacity></SafeAreaView>;
  }

  return (
    <SafeAreaView style={s.safe} edges={['left', 'right', 'bottom']}>
      <StatusBar style="light" />
      <View style={s.content}>
        <Text style={s.title}>Pindai {documentType}</Text>
        <Text style={s.hint}>Sejajarkan seluruh KTP dengan bingkai. Tahan ponsel stabil; aplikasi mengambil tiga sampel untuk mengurangi typo.</Text>
        <View style={s.cameraWrap} onLayout={(event) => setViewport({ width: event.nativeEvent.layout.width, height: event.nativeEvent.layout.height })}>
          {focused && <CameraView ref={cameraRef} style={StyleSheet.absoluteFill} facing="back" responsiveOrientationWhenOrientationLocked={false} />}
          <View onLayout={(event) => {
            const { x, y, width, height } = event.nativeEvent.layout;
            setFrame({ x, y, width, height });
          }} pointerEvents="none" style={s.frame}>
            <View style={s.cornerTL} /><View style={s.cornerTR} /><View style={s.cornerBL} /><View style={s.cornerBR} />
            <Text style={s.frameLabel}>POSISIKAN e-KTP DI SINI</Text>
          </View>
        </View>
        <TouchableOpacity style={s.shutterOuter} onPress={takePhoto} disabled={scanning || busy}>
          {scanning || busy ? <ActivityIndicator color="#137C68" /> : <View style={s.shutterInner} />}
        </TouchableOpacity>
      </View>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  safe: { flex: 1, backgroundColor: '#101A17' },
  content: { flex: 1, paddingHorizontal: 20, paddingBottom: 20, alignItems: 'center' },
  title: { color: '#fff', fontWeight: '700', fontSize: 18, marginTop: 18 },
  hint: { color: '#AAB9B4', textAlign: 'center', fontSize: 12, lineHeight: 19, marginTop: 9, marginHorizontal: 12 },
  cameraWrap: { flex: 1, width: '100%', maxHeight: 480, borderRadius: 20, overflow: 'hidden', marginTop: 24 },
  frame: { position: 'absolute', left: '5%', width: '90%', top: '30%', aspectRatio: KTP_ASPECT_RATIO, borderWidth: 1, borderColor: '#C5EDDD', borderRadius: 10 },
  cornerTL: { position: 'absolute', left: -1, top: -1, width: 28, height: 28, borderLeftWidth: 3, borderTopWidth: 3, borderColor: '#C5EDDD', borderTopLeftRadius: 9 },
  cornerTR: { position: 'absolute', right: -1, top: -1, width: 28, height: 28, borderRightWidth: 3, borderTopWidth: 3, borderColor: '#C5EDDD', borderTopRightRadius: 9 },
  cornerBL: { position: 'absolute', left: -1, bottom: -1, width: 28, height: 28, borderLeftWidth: 3, borderBottomWidth: 3, borderColor: '#C5EDDD', borderBottomLeftRadius: 9 },
  cornerBR: { position: 'absolute', right: -1, bottom: -1, width: 28, height: 28, borderRightWidth: 3, borderBottomWidth: 3, borderColor: '#C5EDDD', borderBottomRightRadius: 9 },
  frameLabel: { position: 'absolute', alignSelf: 'center', bottom: -25, color: '#E5F4ED', fontSize: 9, fontWeight: '700', letterSpacing: 0.5 },
  shutterOuter: { width: 72, height: 72, borderRadius: 40, borderWidth: 3, borderColor: '#DAE9E3', marginTop: 22, alignItems: 'center', justifyContent: 'center' },
  shutterInner: { width: 54, height: 54, borderRadius: 30, backgroundColor: '#fff' },
  permission: { flex: 1, backgroundColor: '#101A17', justifyContent: 'center', padding: 24 },
  permissionButton: { backgroundColor: '#137C68', padding: 16, borderRadius: 12, marginTop: 20, alignItems: 'center' },
  permissionButtonText: { color: '#fff', fontWeight: '700' },
});
