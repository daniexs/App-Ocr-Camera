import { Stack } from 'expo-router';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { FlowProvider } from '../src/FlowContext';

export default function RootLayout() {
  return (
    <SafeAreaProvider>
      <FlowProvider>
        <Stack screenOptions={{ headerTintColor: '#137C68', headerTitleStyle: { fontWeight: '700' }, contentStyle: { backgroundColor: '#F6F8F7' } }}>
          <Stack.Screen name="index" options={{ title: 'Pilih dokumen' }} />
          <Stack.Screen name="camera" options={{ title: 'Ambil foto', orientation: 'portrait', headerStyle: { backgroundColor: '#101A17' }, headerTintColor: '#FFFFFF', headerTitleStyle: { color: '#FFFFFF' }, contentStyle: { backgroundColor: '#101A17' } }} />
          <Stack.Screen name="review" options={{ title: 'Periksa data' }} />
        </Stack>
      </FlowProvider>
    </SafeAreaProvider>
  );
}
